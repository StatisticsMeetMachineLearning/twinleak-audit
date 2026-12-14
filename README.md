<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# TwinLeak-Audit pilot prototype (v0.0.5)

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
    python alarm_study.py
    python extra_methods.py
    python coverage_check.py
    python -m unittest discover -s tests -v

Two more scripts need more than NumPy. real_data_demo.py downloads two published trial datasets at run time and needs network access. llm_demo.py needs requirements-llm.txt and runs in GitHub Actions (llm.yml).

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

**Alarm rules compared (designed after seeing the 80% result, so this is a design study, not a pre-specified test).** alarm_study.py compares the single check at 10 releases with monitoring at several checkpoints; each checkpoint uses delta divided by the number of checkpoints, so coverage holds over all of them. 2000 training, 1000 calibration and 2000 test trajectories.

| rule | alarm on leaky twin | truly over budget (leaky) | alarm on normal twin | truly over budget (normal) | alarm among trajectories truly under budget | mean coverage |
|---|---|---|---|---|---|---|
| single check at 10 | 0.791 | 0.742 | 0.241 | 0.195 | 0.092 | 0.945 |
| monitor 5, 10, 20 | 0.950 | 0.910 | 0.662 | 0.329 | 0.490 | 0.987 |
| monitor 5, 10, 20, 30, 40, 50 | 0.995 | 0.983 | 0.894 | 0.709 | 0.641 | 0.992 |

Monitoring at three checkpoints reaches the 90% target on the leaky twin (0.950), but it also raises the alarm on 49% of trajectories that never really exceed the budget, against 9% for the single check. Detection and false alarms trade off, and the union bound makes each checkpoint's margin wider. No rule here gets both. Choosing the budget, the checkpoints and the false-alarm control is part of the funded work.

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

## Related work and what is new

This is a pilot, so the table says what is close, based on the published abstracts, and what we add. We have not claimed novelty over any single ingredient.

| line of work | what it does | how this project differs |
|---|---|---|
| Privacy odometers and filters (Rogers, Roth, Ullman and Vadhan, 2016) | track the realised differential-privacy loss over adaptively composed analyses | they bound a mechanism's privacy parameter; we estimate what one recipient has learned about one person from the actual releases |
| Pointwise maximal leakage (Saeidian et al., 2023) | a leakage measure robust to arbitrary side information, viewed as a random variable, with composition results | it is a worst-case measure; we estimate a recipient-specific leakage and check the estimate against attackers |
| Conformal privacy auditing (Huang et al., 2026) | conformal sets that certify the re-identification risk of one released document against an LLM attacker | it audits single documents; we keep a cumulative per-recipient ledger over many releases from an explicit statistical model of the person |
| Pointwise maximal leakage envelope (Saeidian, 2026) | the smallest leakage bound that holds with probability 1 - delta under any post-processing, in closed form for a Gaussian mechanism with a Gaussian secret | it is analytical and about a mechanism; we estimate a recipient-specific bound from data and check it against attackers |
| Auditing differential privacy in the black-box setting (Shi and Ma, 2025) | conformal inference with type I error control when auditing a mechanism's DP claim | it audits a mechanism's guarantee; we bound the leakage about a personal attribute |
| LLM attribute inference (Staab et al., 2024) | shows that language models infer personal attributes from text | it shows the threat; we use the attacker as a test of our bound |

What this project adds, to our knowledge: a ledger on the owner's device that is derived from an explicit statistical model of one person (censoring and truncation included), a conformal calibration of the gap between that ledger and trained or language-model attackers, so the bound has finite-sample coverage, and a test of the bound on free text and numbers together. We also treat the audit as a tail decision: the bound is a high quantile, extremal-quantile methods (the generalised Pareto check above) examine it beyond the calibration data, and the plan adds quantile-based attribution of the tail to individual releases. The attribution part is not built yet. Whether this combination is useful on real health twins is exactly what the funded work would test.

## Real recurrent-event data (published trials)

real_data_demo.py downloads two published, de-identified trial datasets at run time from the Rdatasets collection (they are not stored in this repository): bladder cancer recurrence (85 patients, 112 recurrences, placebo versus thiotepa) and chronic granulomatous disease (CGD; 128 patients, 76 serious infections, placebo versus interferon gamma). It needs network access and takes about 4 seconds. The protected attribute is the treatment arm; the recipient sees each patient's events up to a horizon with the follow-up censored. The ledger is a Poisson-rate model per arm; the attacker is a logistic regression on event count and exposure. Patients are the exchangeable units, with 500 random 40/30/30 train/calibration/test splits per row (the splits overlap, so the rows are not independent replications). delta = 0.05. Numbers are in results/real_data.json.

| data | horizon | ledger | coverage (mean, sd) | median gap (bits) | median ledger (bits) | median attack (bits) |
|---|---|---|---|---|---|---|
| bladder | 12 months | censoring-aware | 0.968 (0.050) | 0.44 | 0.03 | 0.03 |
| bladder | 12 months | ignores censoring | 0.970 (0.052) | 0.38 | 0.04 | 0.03 |
| bladder | 30 months | censoring-aware | 0.968 (0.045) | 0.65 | 0.02 | 0.02 |
| bladder | 30 months | ignores censoring | 0.966 (0.052) | 0.60 | 0.06 | 0.03 |
| CGD | 150 days | censoring-aware | 0.983 (0.026) | 0.28 | 0.15 | 0.15 |
| CGD | 150 days | ignores censoring | 0.983 (0.032) | 0.26 | 0.14 | 0.16 |
| CGD | 365 days | censoring-aware | 0.974 (0.037) | 0.72 | 0.27 | 0.14 |
| CGD | 365 days | ignores censoring | 0.974 (0.037) | 0.93 | 0.29 | 0.14 |

What this shows, and what it does not:

- The bound was valid on real patient histories in all 8 rows (mean coverage 0.966 to 0.983) and tight: the median gap was below 1 bit in every row. Coverage is above 0.95 because the calibration sets are small (26 to 38 patients), so the conformal quantile is conservative.
- The leakage is small: a recurrence history reveals little about the treatment arm (median 0.02 to 0.29 bits). This is a weak test of the bound, because there is little leakage to bound.
- The censoring-aware ledger was not clearly better here. It was tighter only at CGD 365 days (gap 0.72 versus 0.93 bits). The 5 to 10 times advantage in the synthetic experiment above did not appear, because these trials have short, fairly uniform follow-up.
- Single runs vary a lot (sd up to 0.05 in coverage), as expected with 26 to 38 test patients.
- We also tried three other protected attributes on the CGD histories (sex, inheritance pattern, treatment centre; rows cgd:sex, cgd:inherit and cgd:centre in results/real_data.json). Coverage was 0.974 to 0.986 and the median leakage was between -0.04 and 0.06 bits, so these histories carry almost no information about them and the bound has little to do. Nothing was dropped.
- Two small trials and a binary attribute are not a health twin. This is a check that the machinery runs on real data and does not break, not evidence about real personal health twins.

## Language-model attackers (real runs, GitHub Actions)

llm_demo.py attacks synthetic free-text notes with open-weight Qwen2.5 models used zero-shot (CPU, run by the llm-attacker workflow, run 49247568792, commit 4fe0210). It compares a correct ledger, a tempered ledger (x0.5) and a ledger blind to free text, against the zero-shot language-model attacker ("llm") and a trained non-language-model attacker ("trained"). delta = 0.05, 150 calibration and 300 test trajectories per cell. Full tables are on the run page.

What the runs show:

- Coverage of the conformal bound was 0.947 to 0.967 for the language-model attackers in all 12 cells (both models, both horizons), including when the ledger ignored free text. With 300 test trajectories the standard error is about 0.013.
- The zero-shot language models are weak attackers. Median attack leakage was negative (worse than the prior) in three of four model-horizon pairs: 0.5B -0.42 bits at t=2 and -0.81 at t=5, 1.5B -1.96 at t=2. Only 1.5B at t=5 was positive (0.87 bits), and its attack exceeded the exact ledger in about half of the trajectories. The bound was therefore valid but loose: the median gap was 1.1 to 4.0 bits. The proposal's tightness criterion is the gap to the strongest attack tested, so these weak attackers do not decide it; they show how loose the bound becomes when the attacker is weak.
- The tightness criterion was met only by the trained attacker with a correct ledger (median gap 0.17 and 0.29 bits). With a blind ledger the gap was 1.1 to 1.25 bits.
- The trained attacker with the correct ledger covered 0.917 at t=2 (below the nominal 0.95 by about 2.6 standard errors) and 0.977 at t=5. We report it rather than hide it. coverage_check.py repeats that cell over 200 seeds with 150 calibration trajectories: mean coverage 0.954 (sd 0.021) at t=2 and 0.952 (sd 0.022) at t=5, with 3.5% to 8.5% of runs at or below 0.917. So 0.917 is consistent with calibration-set noise, which is why the proposal calibrates on hundreds of trajectories.
- These are toy synthetic notes and small models. They show that the pipeline runs end to end with real language models and that the bound did not break; they do not show that stronger attackers cannot exceed it.

## Methodological checks (extra_methods.py)

Three checks designed after the main pilot, in response to its weak points. Synthetic data, 50 releases, delta = 0.05, 20 independent seeds, 2000 training, 1000 calibration and 2000 test trajectories per seed; all results are reported. The script takes about 4 seconds.

**1. Conditional coverage.** The conformal guarantee is marginal over the synthetic population, so we checked coverage inside groups (well-specified ledger).

- Marginal coverage 0.951. By the true protected value, coverage ranged from 0.934 to 0.960.
- By tercile of the ledger value, which the owner can observe, the plain bound covered 0.884 (low), 0.977 (middle) and 0.990 (high). It under-covers where the ledger is low and over-covers where it is high.
- A Mondrian bound with one margin per ledger tercile covered 0.955, 0.952 and 0.954. This is a real finding: the marginal guarantee hid a group-level failure, and the Mondrian bound removes it in this toy.

**2. Calibrating against one attacker or several.** The ledger is blind to the free text. The bound is calibrated either against a numeric-only attacker or against the maximum of three attackers (numeric only, numeric plus text, exact Bayes).

| tested against | coverage, calibrated on numeric-only attacker | coverage, calibrated on maximum of three |
|---|---|---|
| numeric only | 0.951 | 1.000 |
| numeric + text | 0.666 | 0.954 |
| exact Bayes | 0.685 | 0.958 |
| strongest of the three | 0.607 | 0.948 |

A bound calibrated on a weak attacker fails against stronger ones (coverage 0.61 to 0.69). Calibrating on the maximum restores coverage (0.948 to 1.000) at the price of a wider margin (0.87 bits instead of 0.19). The guarantee holds for the attackers in the set, not for attackers outside it.

**3. Repair under shift.** The adversary faces a leakier world than the calibration world (the negative control above). We calibrate on a mixture of worlds.

| calibration worlds | coverage | mean margin (bits) |
|---|---|---|
| one world (calibration = nominal twin) | 0.399 | 1.59 |
| mixture that does not contain the true world | 0.505 | 2.38 |
| mixture that contains the true world | 0.866 | 5.90 |

A mixture helps only if it contains the true world, and even then coverage is 0.866, below 0.95, at a margin four times larger. We did not find a calibration that is both robust and tight. Shift is the main open problem of the method, and the funded work includes it.

## What this is not

- It is a toy. The twin is a Gaussian-plus-Bernoulli model with one categorical attribute, not the latent-state recurrent-event model of the proposal.
- The default adversary is a logistic regression. The language-model attackers above are small, zero-shot and run on toy notes. The proposal's claim-extraction step for free text is replaced here by a ready-made disclosure flag.
- The guarantee is relative to the synthetic population used for calibration. It says nothing about real patient data, which is never used here.
- Pointwise leakage about a categorical attribute saturates at log2(K) bits. The funded work extends the ledger to richer attributes and to Renyi and g-leakage measures.

## Licence and citation

Code: Apache-2.0 (see LICENSE). Text: CC BY 4.0. See CITATION.cff.

Archived releases: [10.5281/zenodo.25167880](https://doi.org/10.5281/zenodo.25167880) (all versions, always the latest). v0.0.1 is 10.5281/zenodo.25167881 and holds the main results table only; v0.0.2 adds the alarm sensitivity, the 20-seed check and the extra experiments. v0.0.3 adds the censoring and tail experiments (10.5281/zenodo.25169100). v0.0.4 adds the language-model attackers, the related-work table and coverage_check.py (10.5281/zenodo.25185659). v0.0.5 adds the real-data check, the alarm study and the three methodological checks (10.5281/zenodo.25195558).
