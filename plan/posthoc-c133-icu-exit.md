# Post hoc sensitivity analysis: patients out of the ICU at the prediction time (C133)

Status: post hoc. Written and hashed 2026-12-03 before any of the analyses below were computed.
Trigger: co-author comment C133 (2026-12-03 revision). Only aggregate counts had been computed
(`results_v2/v4/c133_counts.json`); no model, AUROC or verdict analysis had been run on the subset.

## Problem
The cohort requires the patient to be alive and in hospital 24 h after ICU admission (the
prediction time), but not to be in the ICU. Ventilation and norepinephrine events are ascertained
only within the index ICU stay. Patients whose index stay ended at or before the prediction time
therefore cannot be events (counts: 7,915 of 34,492 ventilation-eligible patients, 0 events;
899 of 4,774 in the test set; 37 of the 200 non-events in the Gate 2 LOW sample).

Hypothesis to check: measurement-process features (time since last measurement, number of
measurements in the last 12 h) may identify ICU exit, which is a structural non-event, so part
of the Gate 1 ventilation gain could reflect ascertainment rather than trajectory information.

## Definition
`icu_exit` = the index ICU stay's `outtime` (mimic_icu.icustays) <= prediction time.

## Analyses
- **S1 (Gate 1, restricted cohort).** Remove `icu_exit` patients from all splits of the
  ventilation-eligible cohort. Refit models A and B with the Gate 1 settings (native missing
  values, same features, same seed) and also A+value, A+process, and A+permuted (as in P5).
  Report the paired test-set ΔAUROC and ΔAUPRC (B − A) with 1,000-resample paired bootstrap
  95% CIs (seed 42), and the ablation gains.
- **S2 (Gate 1, evaluation-only restriction).** Using models A and B fitted on the full
  eligible cohort (as published), evaluate on test patients without `icu_exit`.
- **S3 (Gate 2).** In the registered LOW sample, drop `icu_exit` cases (expected 37, all
  non-events). Recompute for each explainer and condition: verdict AUROC with 95% and 99%
  bootstrap CIs (registered `boot_auroc`) and the registered H1 classification
  (`gate2_status`); TAXAI − Static paired difference; model A, model B and rule-control AUROCs;
  and the post hoc Firth incremental test (P4 rule unchanged).
- **S4 (norepinephrine Gate 1).** As S1 for norepinephrine initiation.

## Interpretation rules (fixed now)
- Ventilation Gate 1 rule unchanged: open if ΔAUROC >= 0.010 with a 95% CI excluding zero;
  closed if the upper limit < 0.010; otherwise inconclusive. S1 is the primary sensitivity
  result. If S1 is not open, the main text states that the Gate 1 result depended on including
  patients already out of the ICU.
- Measurement-process attribution: if the A+process gain in S1 is less than half of its
  full-cohort value (+0.053), the manuscript states that part of the measurement-process signal
  reflected ICU exit. The P5 rule (a family recovers at least half of B's gain with a CI
  excluding zero) is re-applied in S1.
- Gate 2: if any explainer's H1 classification changes in S3, the change is reported in the
  main text. The registered classifications remain the primary result.
- No result here alters a registered result; all are labelled post hoc.

## Code
`src/pipeline_v2/posthoc_c133.py` (hashed with this plan). Output: `data_v2/v4/posthoc_c133.json`
(aggregate only), copied to `results_v2/v4/posthoc_c133.json`.
