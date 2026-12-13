<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# TwinLeak-Audit pilot prototype (v0.0.1)

A small, runnable prototype of the method proposed in "TwinLeak-Audit: Statistical Bounds and Adversarial Auditing for Cumulative Privacy Leakage in Personal Health Twins".
It runs on synthetic data only, needs only Python and NumPy, and rebuilds every number below with one command.

## What it demonstrates

1. **A statistical twin.** A protected attribute S (one of 8 categories) generates two kinds of release: a noisy numeric summary and a binary free-text disclosure flag.
2. **A per-recipient leakage ledger.** The recipient starts from a prior. After each release the ledger updates the recipient's posterior and records cumulative leakage in bits: log2(posterior of the true value / prior of the true value).
3. **A conformal upper bound.** A data-driven adversary (multinomial logistic regression trained on separate synthetic trajectories) achieves some leakage on each trajectory. The score is adversary leakage minus ledger leakage. The (1 - delta) split-conformal quantile of the scores over calibration trajectories is added to the ledger value. Coverage is finite-sample valid across independent trajectories, which are exchangeable by construction, without assuming that the ledger's model is right.
4. **A budget alarm.** The audit raises an alarm when the bound exceeds a chosen leakage budget.

## Run it

    pip install -r requirements.txt
    python run_demo.py
    python -m unittest discover -s tests -v

The demo takes about one second. The larger run (T = 1000, 5000 test trajectories) is

    python run_demo.py --full

Results are written to results/summary.json and results/summary.md. The seed is fixed (2026) and the dependency is pinned.

## Results of the default run

delta = 0.05, 2000 training, 1000 calibration and 2000 test trajectories per scenario. Leakage is in bits. The maximum possible is 3 bits (8 categories, uniform prior).

| ledger | releases t | coverage | median ledger | median attack | median bound | median gap |
|---|---|---|---|---|---|---|
| well-specified ledger | 10 | 0.947 | 0.39 | 0.40 | 0.60 | 0.22 |
| well-specified ledger | 50 | 0.957 | 1.19 | 1.17 | 1.39 | 0.21 |
| well-specified ledger | 200 | 0.948 | 2.05 | 2.05 | 2.23 | 0.18 |
| ledger ignores free text | 10 | 0.950 | 0.36 | 0.38 | 0.95 | 0.56 |
| ledger ignores free text | 50 | 0.962 | 1.11 | 1.14 | 1.93 | 0.77 |
| ledger ignores free text | 200 | 0.950 | 1.95 | 2.05 | 2.79 | 0.75 |
| ledger understates noise (x0.5) | 10 | 0.947 | 0.55 | 0.43 | 5.93 | 5.44 |
| ledger understates noise (x0.5) | 50 | 0.961 | 1.44 | 1.22 | 7.86 | 6.62 |
| ledger understates noise (x0.5) | 200 | 0.951 | 2.57 | 2.07 | 9.31 | 6.96 |

Alarm (bound > 1.0 bit after 10 releases): normal twin 0.230, leaky twin 0.801
Ledger update: 7.2 microseconds per release

How to read it:

- **Validity (criterion i).** Coverage is about 0.95 in every scenario, including the two where the ledger's model is wrong. With 2000 test trajectories, values within about 0.01 of 0.95 are sampling noise.
- **Tightness (criterion ii).** With a correct ledger the median gap between bound and best attack is below 0.25 bits. If the ledger ignores the free-text channel, the bound stays valid but is looser (gap 0.5 to 0.8 bits). If the ledger understates the numeric noise, the bound stays valid but is very loose (gap above 5 bits): the large conformal margin is itself the signal that the model is misspecified.
- **Alarm (criterion iii).** With a 1-bit budget checked after 10 releases, the alarm fires in about 80% of deliberately leaky trajectories and 23% of normal ones. The target of the proposal is 90% on leaky trajectories, so this toy does **not** meet that criterion yet. We report it as it is: designing the alarm rule (budget, release count, false-alarm control) is part of the funded work. The first version of this demo checked after 50 releases and gave a false-alarm rate of 72%, because by then even the normal twin has leaked more than 1 bit; we moved the check to 10 releases before fixing the numbers reported here.
- **Speed (criterion iv).** A ledger update takes about 7 microseconds per release on one CPU core, far below the 2 seconds per release target.

## What this is not

- It is a toy. The twin is a Gaussian-plus-Bernoulli model with one categorical attribute, not the latent-state recurrent-event model of the proposal.
- The adversary is a logistic regression, not an open-weight language model. The proposal's claim-extraction step for free text is replaced here by a ready-made disclosure flag.
- The guarantee is relative to the synthetic population used for calibration. It says nothing about real patient data, which is never used here.
- Pointwise leakage about a categorical attribute saturates at log2(K) bits. The funded work extends the ledger to richer attributes and to Renyi and g-leakage measures.

## Licence and citation

Code: Apache-2.0 (see LICENSE). Text: CC BY 4.0. See CITATION.cff.
