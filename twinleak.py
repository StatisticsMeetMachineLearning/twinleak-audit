# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""TwinLeak-Audit pilot prototype (v0.0.3): a toy statistical twin, a per-recipient leakage
ledger and a conformal upper bound calibrated against a data-driven adversary.

Everything here is deliberately small and synthetic. The protected attribute S is one
of K categories (for example a diagnosis group). Each release is a noisy numeric
summary and a binary free-text disclosure flag, both generated from S.
"""
import math
import time

import numpy as np

LOG2 = math.log(2.0)


class Twin:
    """Generative model of the releases: x_t ~ N(mu[S], sigma^2), m_t ~ Bernoulli(a[S])."""

    def __init__(self, K=8, mu_max=0.7, sigma=1.0, a_lo=0.10, a_hi=0.20, pop_prior=None):
        self.K = K
        self.pop_prior = None if pop_prior is None else np.asarray(pop_prior, float)
        self.mu = np.linspace(0.0, mu_max, K)
        self.sigma = sigma
        self.a = np.linspace(a_lo, a_hi, K)

    def simulate(self, n, T, rng):
        S = rng.integers(0, self.K, size=n) if self.pop_prior is None else rng.choice(self.K, size=n, p=self.pop_prior)
        x = rng.normal(self.mu[S][:, None], self.sigma, size=(n, T))
        m = (rng.random((n, T)) < self.a[S][:, None]).astype(float)
        return S, x, m


def log_lik_per_release(x, m, model, use_text=True):
    """Return log P(release | S=k) for every class k: array of shape (..., K)."""
    mu, sigma, a = model.mu, model.sigma, model.a
    ll = -((x[..., None] - mu) ** 2) / (2.0 * sigma ** 2)
    if use_text:
        ll = ll + m[..., None] * np.log(a) + (1.0 - m[..., None]) * np.log(1.0 - a)
    return ll


def _log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def ledger_leakage_bits(S, x, m, model, prior, checkpoints, use_text=True):
    """Cumulative leakage in bits about the true value, at each checkpoint t.

    leakage_t = log2( posterior_t(S) / prior(S) ), where the posterior is the recipient's
    Bayesian update given the first t releases and the ledger's model of the twin.
    """
    ll = np.cumsum(log_lik_per_release(x, m, model, use_text), axis=1)
    out = []
    for t in checkpoints:
        logpost = _log_softmax(np.log(prior) + ll[:, t - 1, :])
        lp_true = logpost[np.arange(len(S)), S]
        out.append((lp_true - np.log(prior[S])) / LOG2)
    return np.array(out).T  # (n, len(checkpoints))


class Ledger:
    """Streaming per-recipient ledger kept on the owner's device."""

    def __init__(self, model, prior, use_text=True):
        self.model, self.prior, self.use_text = model, np.asarray(prior), use_text
        self.logpost = np.log(self.prior)
        self.t = 0

    def update(self, x, m):
        ll = log_lik_per_release(np.array(x), np.array(m), self.model, self.use_text)
        self.logpost = _log_softmax(self.logpost + ll)
        self.t += 1

    def leakage_bits(self, s_true):
        return (self.logpost[s_true] - math.log(self.prior[s_true])) / LOG2


def fit_softmax(F, y, K, steps=30, l2=1e-6):
    """Multinomial logistic regression by damped Newton steps: the model-free adversary."""
    mu, sd = F.mean(axis=0), F.std(axis=0) + 1e-12
    Z = np.c_[np.ones(len(F)), (F - mu) / sd]
    n, d = Z.shape
    W = np.zeros((d, K))
    Y = np.eye(K)[y]
    for _ in range(steps):
        P = np.exp(_log_softmax(Z @ W))
        G = Z.T @ (P - Y) / n + l2 * W
        Pk = P[:, :, None] * (np.eye(K)[None] - P[:, None, :])  # (n, K, K)
        H = np.einsum("nd,ne,nkl->dkel", Z, Z, Pk) / n
        H = H.reshape(d * K, d * K) + l2 * np.eye(d * K)
        step = np.linalg.solve(H, G.reshape(-1)).reshape(d, K)
        W -= step
        if np.abs(step).max() < 1e-8:
            break
    return mu, sd, W


def adversary_leakage_bits(adv, F, S, prior):
    mu, sd, W = adv
    Z = np.c_[np.ones(len(F)), (F - mu) / sd]
    logq = _log_softmax(Z @ W)
    logq = np.maximum(logq, math.log(1e-6))
    return (logq[np.arange(len(S)), S] - np.log(prior[S])) / LOG2


def adversary_features(x, m, t, rich=False):
    base = [x[:, :t].sum(axis=1), m[:, :t].sum(axis=1)]
    if rich:  # extra, non-sufficient features: squares, interaction, recent window
        base += [(x[:, :t] ** 2).sum(axis=1), (x[:, :t] * m[:, :t]).sum(axis=1),
                 x[:, max(0, t - 5):t].mean(axis=1), m[:, max(0, t - 5):t].mean(axis=1)]
    return np.c_[tuple(base)]


def conformal_margin(scores, delta):
    """Split-conformal quantile: finite-sample (1 - delta) coverage if scores are exchangeable."""
    n = len(scores)
    k = math.ceil((n + 1) * (1.0 - delta))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def audit(twin, ledger_model, use_text, checkpoints, n_train, n_cal, n_test, delta, rng, prior,
          rich=False, real_twin=None):
    """Calibrate a leakage bound on synthetic trajectories and test it on fresh ones."""
    T = max(checkpoints)
    sets = {}
    real = twin if real_twin is None else real_twin  # world the adversary actually faces
    for name, n, w in (("train", n_train, real), ("cal", n_cal, twin), ("test", n_test, real)):
        sets[name] = w.simulate(n, T, rng)
    rows = []
    L = {k: ledger_leakage_bits(v[0], v[1], v[2], ledger_model, prior, checkpoints, use_text)
         for k, v in sets.items()}
    for j, t in enumerate(checkpoints):
        S, x, m = sets["train"]
        adv = fit_softmax(adversary_features(x, m, t, rich), S, twin.K)
        A = {}
        for k in ("cal", "test"):
            Sk, xk, mk = sets[k]
            A[k] = adversary_leakage_bits(adv, adversary_features(xk, mk, t, rich), Sk, prior)
        margin = max(conformal_margin(A["cal"] - L["cal"][:, j], delta), 0.0)
        bound = L["test"][:, j] + margin
        rows.append({
            "t": t,
            "margin_bits": margin,
            "coverage": float(np.mean(A["test"] <= bound)),
            "median_ledger_bits": float(np.median(L["test"][:, j])),
            "median_attack_bits": float(np.median(A["test"])),
            "median_bound_bits": float(np.median(bound)),
            "median_gap_bits": float(np.median(bound - A["test"])),
            "_bound": bound,
            "_attack": A["test"],
        })
    return rows


def streaming_time_per_release(twin, n_releases=2000, seed=0):
    """Wall-clock seconds per ledger update on one CPU core."""
    rng = np.random.default_rng(seed)
    S, x, m = twin.simulate(1, n_releases, rng)
    led = Ledger(twin, np.full(twin.K, 1.0 / twin.K))
    t0 = time.perf_counter()
    for i in range(n_releases):
        led.update(x[0, i], m[0, i])
    return (time.perf_counter() - t0) / n_releases
