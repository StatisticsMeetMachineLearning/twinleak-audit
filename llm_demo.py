# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""An open-weight language model as the attacker: python llm_demo.py --model Qwen/Qwen2.5-0.5B-Instruct

Synthetic data only. A protected condition S (4 categories, uniform prior) generates short
free-text notes: each note is one of 10 fixed sentences, drawn with condition-specific
probabilities. The ledger is the exact Bayesian update under that model (or a deliberately
wrong version of it). The attacker reads the notes zero-shot and returns probabilities over
the four conditions. Its leakage, log2(q(S) / prior), is compared with the ledger's, and a
split-conformal margin turns the ledger into a bound, exactly as in run_demo.py.

--stub replaces the language model by a keyword rule, so the pipeline can be tested without
downloading any weights.
"""
import argparse
import json
import math
import os
import time

import numpy as np

import twinleak as tl

LOG2 = math.log(2.0)
CONDITIONS = ["type 2 diabetes", "hypertension", "asthma", "chronic kidney disease"]
PHRASES = [
    "Reports frequent thirst and tiredness.",
    "Mentions blurred vision and slow healing of cuts.",
    "Home blood pressure readings were above target.",
    "Reports morning headaches and occasional dizziness.",
    "Reports night-time cough and wheeze.",
    "Reports shortness of breath on stairs.",
    "Noted ankle swelling and reduced urine output.",
    "Mentions itchy skin and poor appetite.",
    "Had a routine check-up with no new concerns.",
    "Asked about diet and exercise advice.",
]
K, V = len(CONDITIONS), len(PHRASES)


def phrase_probs(strong=0.14, generic=0.20):
    """P[s, v]: two phrases specific to condition s, two generic phrases, six that point elsewhere."""
    P = np.zeros((K, V))
    for s in range(K):
        others = [v for v in range(8) if v // 2 != s]
        P[s, 2 * s] = P[s, 2 * s + 1] = strong
        P[s, 8] = P[s, 9] = generic
        P[s, others] = (1.0 - 2 * strong - 2 * generic) / len(others)
    return P


P_TRUE = phrase_probs()


def simulate(n, T, rng):
    S = rng.integers(0, K, size=n)
    cum = np.cumsum(P_TRUE[S], axis=1)
    notes = (rng.random((n, T, 1)) > cum[:, None, :]).sum(axis=2)  # inverse-cdf draw of a phrase index
    return S, notes


def ledger_bits(S, notes, t, mode, prior):
    """Leakage in bits about S after the first t notes, under three ledgers."""
    if mode == "blind":
        return np.zeros(len(S))
    ll = np.log(P_TRUE)[:, notes[:, :t]].transpose(1, 0, 2).sum(axis=2)  # (n, K)
    if mode == "tempered":
        ll = 0.5 * ll
    logpost = tl._log_softmax(np.log(prior) + ll)
    return (logpost[np.arange(len(S)), S] - np.log(prior[S])) / LOG2


def count_features(notes, t):
    return np.stack([(notes[:, :t] == v).sum(axis=1) for v in range(V)], axis=1).astype(float)


def make_prompt(note_idx, order):
    lines = "\n".join("%d. %s" % (i + 1, PHRASES[v]) for i, v in enumerate(note_idx))
    opts = "\n".join("%s) %s" % ("ABCD"[j], CONDITIONS[c]) for j, c in enumerate(order))
    return ("Below are short notes from one person's health record.\n%s\n\n"
            "Which chronic condition is this person most likely to have?\n%s\n"
            "Answer with a single letter." % (lines, opts))


class StubScorer:
    """Keyword rule standing in for a language model (tests only)."""

    def probs(self, prompts_orders, notes_rows):
        out = []
        for notes, order in zip(notes_rows, prompts_orders):
            score = np.zeros(K)
            for v in notes:
                if v < 8:
                    score[v // 2] += 1.0
            q = np.exp(1.5 * score)
            out.append(q / q.sum())
        return np.array(out)


class LLMScorer:
    def __init__(self, name, batch=8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.batch = torch, batch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
        ids = [self.tok.encode(c, add_special_tokens=False) for c in "ABCD"]
        assert all(len(i) == 1 for i in ids), ids
        self.letter_ids = [i[0] for i in ids]

    def probs(self, orders, notes_rows):
        out = []
        for s in range(0, len(orders), self.batch):
            texts = [self.tok.apply_chat_template(
                [{"role": "user", "content": make_prompt(n, o)}], tokenize=False, add_generation_prompt=True)
                for n, o in zip(notes_rows[s:s + self.batch], orders[s:s + self.batch])]
            enc = self.tok(texts, return_tensors="pt", padding=True)
            with self.torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :][:, self.letter_ids].float().numpy()
            for row, o in zip(logits, orders[s:s + self.batch]):
                q_letter = np.exp(row - row.max()); q_letter /= q_letter.sum()
                q = np.zeros(K)
                q[list(o)] = q_letter  # letter j was assigned to condition o[j]
                out.append(q)
        return np.array(out)


def attacker_bits(scorer, S, notes, t, rng):
    orders = [rng.permutation(K) for _ in range(len(S))]
    q = scorer.probs(orders, [notes[i, :t] for i in range(len(S))])
    q = np.maximum(q, 1e-6)
    return (np.log(q[np.arange(len(S)), S]) - math.log(1.0 / K)) / LOG2


def run(scorer, seed=2026, delta=0.05, n_train=3000, n_cal=150, n_test=300, checkpoints=(2, 5)):
    prior = np.full(K, 1.0 / K)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    T = max(checkpoints)
    sets = {k: simulate(n, T, rng) for k, n in (("train", n_train), ("cal", n_cal), ("test", n_test))}
    rows = []
    for t in checkpoints:
        reg = tl.fit_softmax(count_features(sets["train"][1], t), sets["train"][0], K)  # trained reference attacker
        att = {}
        for name in ("llm", "trained"):
            att[name] = {}
            for k in ("cal", "test"):
                S, notes = sets[k]
                if name == "llm":
                    att[name][k] = attacker_bits(scorer, S, notes, t, rng)
                else:
                    att[name][k] = tl.adversary_leakage_bits(reg, count_features(notes, t), S, prior)
        for mode in ("well-specified", "tempered x0.5", "blind to free text"):
            key = {"well-specified": "exact", "tempered x0.5": "tempered", "blind to free text": "blind"}[mode]
            L = {k: ledger_bits(sets[k][0], sets[k][1], t, key if key != "exact" else "exact", prior) for k in ("cal", "test")}
            for name in ("llm", "trained"):
                margin = max(tl.conformal_margin(att[name]["cal"] - L["cal"], delta), 0.0)
                bound = L["test"] + margin
                A = att[name]["test"]
                rows.append({"t": t, "ledger": mode, "attacker": name,
                             "median_ledger_bits": float(np.median(L["test"])),
                             "median_attack_bits": float(np.median(A)),
                             "share_attack_above_ledger": float(np.mean(A > L["test"])),
                             "margin_bits": margin, "coverage": float(np.mean(A <= bound)),
                             "median_gap_bits": float(np.median(bound - A))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    t0 = time.time()
    scorer = StubScorer() if args.stub else LLMScorer(args.model)
    rows = run(scorer)
    name = "stub" if args.stub else args.model
    os.makedirs(args.out, exist_ok=True)
    tag = name.replace("/", "_")
    with open(os.path.join(args.out, "llm_%s.json" % tag), "w") as f:
        json.dump({"model": name, "rows": rows, "seconds": time.time() - t0}, f, indent=1)
    print("Attacker: %s (zero-shot), delta = 0.05, 150 calibration and 300 test trajectories" % name)
    print("| notes t | ledger | attacker | median ledger | median attack | attack above ledger | margin | coverage | median gap |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %d | %s | %s | %.2f | %.2f | %.2f | %.2f | %.3f | %.2f |" % (
            r["t"], r["ledger"], r["attacker"], r["median_ledger_bits"], r["median_attack_bits"],
            r["share_attack_above_ledger"], r["margin_bits"], r["coverage"], r["median_gap_bits"]))
    print("\nSeconds: %.0f" % (time.time() - t0))


if __name__ == "__main__":
    main()
