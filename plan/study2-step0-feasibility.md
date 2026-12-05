# Study 2, step 0: feasibility of a corrected explainer-ceiling test (no language models)

Status: design-stage analysis for a revised registration. Written and hashed 2026-12-04 before
computation. No explainer output is generated or read.

## Purpose
Study 1's positive control fell to chance among patients still in the ICU (0.540) and never reached
the 0.60 threshold. Before registering a corrected study, establish whether any readout of model B's
information can detect signal among LOW-label patients at risk, and how large a confirmatory sample
must be. If no control registers signal, an explainer test in this population is not interpretable.

## Population
Ventilation-eligible patients still in the ICU at the prediction time, excluding limiting code
status at the prediction time and neuro intermediate or step-down units (as in
plan/posthoc-crossfit-refined.md): 22,472 patients, 778 events.

## Predictions
Out-of-fold probabilities for models A and B from cross-fitting over the five anchor-year groups,
five repeats averaged (functions of `posthoc_crossfit.py`, unchanged). LOW label: model A
probability < 0.0647 (the Study 1 threshold, kept fixed); the share LOW is reported.

## Sets
- **Calibration set:** anchor years 2017-2019 and 2020-2022 (Study 1 validation and test periods).
  Outcome-based metrics are computed only here.
- **Reserve (candidate confirmatory set):** anchor years 2008-2016. Only counts are computed
  (patients, LOW patients, LOW events, and how many were in any Study 1 explainer sample). No
  outcome-based metric.

## Calibration metrics (LOW stratum, calibration set; bootstrap 95% CI, 1,000 resamples, seed 42)
- C1. Rebuilt rule control: verdict +1 if pB > pA, else -1; AUROC.
- C2. Best ternary readout: +1 if log(pB/pA) is in its top tertile, -1 if in its bottom tertile,
  0 otherwise (tertiles within the calibration LOW stratum); AUROC. Upper bound for a verdict.
- C3. Model B probability: AUROC of pB (upper bound for a probability readout) and of pA; paired
  difference pB - pA.
- C4. Added information: likelihood-ratio test of logit(pB) beyond logit(pA) (logistic regression).
- Also reported on the outcome-enriched design of Study 1 (all events plus an equal number of
  non-events drawn at random, seed 11) to show the expected values in an enriched sample.

## Power (computed from C1 and C3)
Hanley-McNeil standard errors for an enriched 1:1 sample with k events: the smallest k for which
(a) C1's 95% CI excludes 0.5 with 90% power, and (b) a paired explainer-minus-control difference of
-0.05 is detectable with 80% power (correlation 0 assumed, conservative).

## Decision rules (fixed now)
- If C1's 95% CI lies above 0.5 in the calibration set and the reserve holds at least the k from
  power (a) in LOW, a corrected confirmatory study in the reserve is feasible; its primary endpoint
  will be explainer-minus-control and added information beyond model A, with thresholds fixed from
  the calibration values before registration.
- If C1 does not exceed chance but C3 does, the verdict format is the bottleneck; the corrected study
  uses a probability readout as primary.
- If C3 does not exceed chance, no readout can register signal in this population; the paper states
  that the explainer ceiling cannot be tested for ventilation among patients at risk, and Study 2 is
  not run in this population.

## Code
`src/pipeline_v2/study2_feasibility.py` (hashed with this plan). Output
`data_v2/v4/study2_feasibility.json` (aggregate only).
