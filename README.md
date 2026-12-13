<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# TwinLeak-Audit pilot prototype (v0.0.3)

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
    python methods_demo.py
    python -m unittest discover -s tests -v

The main demo takes about six seconds and the methods demo about three. The larger run (T = 1000, 5000 test trajectories) is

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

Alarm (bound > 1.0 bit after 10 releases), normal twin: alarm rate 0.230; truly over budget 0.177; sensitivity 1.000
Alarm (bound > 1.0 bit after 10 releases), leaky twin: alarm rate 0.801; truly over budget 0.734; sensitivity 1.000
Coverage over 20 seeds, t=10: min 0.935, mean 0.950, max 0.959
Coverage over 20 seeds, t=50: min 0.928, mean 0.951, max 0.971
Coverage over 20 seeds, t=200: min 0.935, mean 0.947, max 0.967
Ledger update: 7.2 microseconds per release

How to read it:

- **Validity (criterion i).** Coverage is about 0.95 in every scenario, including the two where the ledger's model is wrong. With 2000 test trajectories, values within about 0.01 of 0.95 are sampling noise. Repeating the well-specified audit over 20 independent seeds gives mean coverage 0.950, 0.951 and 0.947 at 10, 50 and 200 releases, with single runs between 0.928 and 0.971.
- **Tightness (criterion ii).** With a correct ledger the median gap between bound and best attack is below 0.25 bits. If the ledger ignores the free-text channel, the bound stays valid but is looser (gap 0.5 to 0.8 bits). If the ledger understates the numeric noise, the bound stays valid but is very loose (gap above 5 bits): the large conformal margin is itself the signal that the model is misspecified.
- **Alarm (criterion iii).** With a 1-bit budget checked after 10 releases, the alarm fires in about 80% of deliberately leaky trajectories and 23% of normal ones. The target of the proposal is 90% on leaky trajectories, so this toy does **not** meet that criterion yet. Sensitivity is a separate quantity that we added **after** seeing these results, so it is not a pre-specified criterion: among trajectories whose best attack really exceeds the budget (73% of leaky and 18% of normal ones), the alarm fired in 100%. The remaining gap to 90% therefore comes from leaky trajectories that are still under the 1-bit budget at release 10, which a valid bound should not flag. We report it as it is: designing the alarm rule (budget, release count, false-alarm control) is part of the funded work. The first version of this demo checked after 50 releases and gave a false-alarm rate of 72%, because by then even the normal twin has leaked more than 1 bit; we moved the check to 10 releases before fixing the numbers reported here.
- **Speed (criterion iv).** A ledger update takes about 7 microseconds per release on one CPU core, far below the 2 seconds per release target.

## Extra experiments

These were written into run_demo.py before they were run, and every result is reported. All use the correct ledger unless stated, 50 releases and delta = 0.05 unless stated.

| experiment | result |
|---|---|
| nominal level 0.80 / 0.90 / 0.95 / 0.99 (2000 test trajectories) | coverage 0.785 / 0.912 / 0.955 / 0.984 |
| calibration set of 50 / 100 / 300 / 1000 trajectories (20 seeds each) | mean coverage 0.967 / 0.957 / 0.949 / 0.950; worst single run 0.878 / 0.914 / 0.919 / 0.931; mean margin 0.38 / 0.33 / 0.28 / 0.29 bits |
| richer adversary with six features instead of two | coverage 0.948, median gap 0.33 bits |
| skewed population (30% to 3% across categories) while the recipient assumes a uniform prior | coverage 0.958, median gap 0.75 bits |
| **negative control:** the adversary faces a leakier world than the one used for calibration | coverage **0.373**, median gap -0.95 bits |

How to read it:

- Coverage follows the nominal level at every delta. The 0.785 against a nominal 0.80 is 1.7 standard errors below it at this test size; we did not repeat the run to improve it.
- Small calibration sets keep the average coverage but make single runs more variable (0.878 in the worst case with 50 trajectories), which is why the proposal calibrates on hundreds of trajectories.
- The extra features do not let the adversary beat the bound, as expected: in this toy the two original features are already sufficient.
- **The guarantee fails when calibration does not resemble the world.** In the negative control the bound covers only 37% of attacks and the median gap is negative. This is the limitation stated in the proposal: the bound holds relative to the synthetic population used for calibration, so the funded work includes tests of how sensitive it is to model and prior misspecification.

## Methods experiments: censoring and tails

A second command, python methods_demo.py, takes about 3 seconds and tests two ideas that matter for real health records. Synthetic data only; the numbers are in results/methods.json.

**Censored recurrent events.** The twin generates hospital admissions as a Poisson process with a risk-group rate (4 groups, 0.5 to 1.5 admissions per year). The recipient sees each person's history only up to an individual follow-up time, so the last gap is censored. Three ledgers are compared, each with its own conformal bound (delta = 0.05, 1500 calibration and 3000 test trajectories):

| mean follow-up (years) | ledger | median gap to best attack (bits) | coverage |
|---|---|---|---|
| 1 | censoring-aware | 0.05 | 0.942 |
| 1 | censored gap counted as an event | 0.93 | 0.950 |
| 1 | censored gap dropped | 0.75 | 0.951 |
| 3 | censoring-aware | 0.08 | 0.948 |
| 3 | censored gap counted as an event | 0.93 | 0.952 |
| 3 | censored gap dropped | 1.39 | 0.953 |
| 10 | censoring-aware | 0.17 | 0.956 |
| 10 | censored gap counted as an event | 0.72 | 0.961 |
| 10 | censored gap dropped | 1.19 | 0.954 |

All three bounds are valid. Handling the censoring correctly makes the bound 5 to 10 times tighter, and the extra looseness of the naive ledgers is the signal that their model is wrong.

**Extreme-value extrapolation of the margin.** With 1000 calibration trajectories, the conformal margin at delta = 0.001 is the largest score, and at delta = 0.0002 no finite bound exists. A generalised Pareto fit (probability-weighted moments, top 10% of scores) extrapolates instead. Averages over 20 repeats, each checked on 20000 fresh trajectories:

| delta | method | mean coverage | worst repeat | mean margin (bits) |
|---|---|---|---|---|
| 0.001 | conformal (largest score) | 0.9989 | 0.9953 | 0.61 |
| 0.001 | generalised Pareto | 0.9986 | 0.9957 | 0.56 |
| 0.0002 | conformal | no finite bound | | |
| 0.0002 | generalised Pareto | 0.9994 | 0.9975 | 0.71 |

The extrapolation is slightly anti-conservative: at delta = 0.0002 the target coverage is 0.9998 and the fit reaches 0.9994, so it fails about three times as often as intended. It has no finite-sample guarantee, unlike the conformal bound. We therefore use it as a tail diagnostic that flags when the conformal margin is too small to trust, not as a replacement for the bound.

## What this is not

- It is a toy. The twin is a Gaussian-plus-Bernoulli model with one categorical attribute, not the latent-state recurrent-event model of the proposal.
- The adversary is a logistic regression, not an open-weight language model. The proposal's claim-extraction step for free text is replaced here by a ready-made disclosure flag.
- The guarantee is relative to the synthetic population used for calibration. It says nothing about real patient data, which is never used here.
- Pointwise leakage about a categorical attribute saturates at log2(K) bits. The funded work extends the ledger to richer attributes and to Renyi and g-leakage measures.

## Licence and citation

Code: Apache-2.0 (see LICENSE). Text: CC BY 4.0. See CITATION.cff.

Archived releases: [10.5281/zenodo.25167880](https://doi.org/10.5281/zenodo.25167880) (all versions, always the latest). v0.0.1 is 10.5281/zenodo.25167881 and holds the main results table only; v0.0.2 adds the alarm sensitivity, the 20-seed check and the extra experiments.
