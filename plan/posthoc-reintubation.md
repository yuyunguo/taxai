# Post hoc analysis: including patients extubated before the prediction time

Status: post hoc. Written and hashed 2026-12-04 before the analyses below were computed.

## What was already known before this plan
- The ventilation task excluded every patient with invasive ventilation or a tracheostomy starting
  at or before the prediction time (ICU admission + 24 h): 20,204 of 54,696. Of these, 10,812 had
  no ventilation episode continuing past the prediction time (counts include tracheostomy
  episodes; `results_v2/v4/vent_exclusion_timing.json`).
- No outcome (reintubation) count and no model has been computed for these patients.
- Gate 1 for ventilation among patients in the ICU (primary): +0.022 (-0.007 to 0.050).

## Definitions
- `extubated`: at least one InvasiveVent episode starting at or before the prediction time, no
  Tracheostomy episode starting at or before it, and every such episode ended at or before the
  prediction time (`mimic_derived.ventilation`, index ICU stay).
- Outcome (`reintubation` for this group; identical to the registered ventilation outcome): an
  InvasiveVent episode starting in (prediction time, prediction time + 24 h] in the index ICU
  stay. The derived table starts a new episode after a status change or a long charting gap, so
  some new episodes may not be true reintubations; this is reported as a caveat.
- `in ICU`: index ICU stay not ended by the prediction time (plan/posthoc-c133-icu-exit.md).
- `prior_vent`: indicator, 1 for extubated patients, 0 for the currently eligible.

## Analyses (Gate 1 settings: refitted XGBoost, native missing values, same seed; test-set paired
bootstrap, 1,000 resamples, seed 42)
- **R0 (descriptive).** Counts of extubated patients and events, overall, in the ICU, and by split.
- **R1.** Extubated patients in the ICU only: model B versus model A.
- **R2 (this analysis's primary).** Currently eligible plus extubated patients, in the ICU:
  model B versus model A, with `prior_vent` added to both models so that the gain cannot come from
  identifying group membership.
- **R3.** As R2 in all eligible patients (sensitivity).
Each reports delta AUROC and delta AUPRC and is classified with the Gate 1 rule (open if delta
AUROC >= 0.010 with 95% CI excluding 0; closed if upper limit < 0.010; inconclusive otherwise).
R1 is also classified, but with few events it is expected to be imprecise.

## Interpretation rules (fixed now)
- The primary Gate 1 classification (current eligibility, in the ICU) is unchanged.
- R0 and R2 are reported in one main-text sentence whatever their result; all in the Supplement.
- If R1 is open, the main text states that among extubated patients the trajectory added
  information about reintubation. Otherwise it states that it was not demonstrated.

## Code
`src/pipeline_v2/posthoc_reintubation.py` (hashed with this plan). Output
`data_v2/v4/posthoc_reintubation.json` (aggregate only), copied to `results_v2/v4/`.
