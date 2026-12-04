# Post hoc sensitivity analysis: Gate 1 with blood gases in models A and B

Status: post hoc. Written and hashed 2026-12-03 before the analyses below were computed.

## What was already known before this plan
- Models A and B use 15 laboratory tests; the four blood gases shown to the explainers (pH, pCO2,
  base excess, calculated total CO2) are not features. PO2 is in neither the models nor the chart.
  Model A's `count_lab` counts every laboratory event, blood gases included.
- Whether any blood gas was drawn discriminated ventilation among LOW-label Gate 2 cases in the
  ICU (AUROC 0.576, 0.527 to 0.628; plan/posthoc-bg-presence.md).
- Gate 1 for ventilation in the ICU (primary): +0.022 (-0.007 to 0.050), inconclusive; all
  eligible: +0.066, open (plan/posthoc-c133-icu-exit.md).
No model containing blood-gas features has been fitted.

## Question
Model A is the prediction being explained, so the primary Gate 1 analysis must use its features
and is not changed by this analysis. This sensitivity analysis asks a different question: if the
base model also had the blood gases, would the trajectory still add information, and how much do
blood gases add to the base model itself?

## Features
- `BG` = pH, pCO2, Base_Excess, Calculated_Total_CO2 (the blood gases shown to the explainers).
- `BG_agg`: the eight aggregate statistics of model A for each BG variable
  (`build._series_features`), 32 columns.
- `BG_dyn`: the nine dynamics statistics of model B for each BG variable (same definitions as
  `info_ceiling.dynamics_features`), 36 columns.
- A' = A + BG_agg. B' = A' + model B's dynamics + BG_dyn.
- Columns with no observed values are dropped (as in the original builds); counts are reported.

## Cohort and models
Ventilation-eligible cohort; same outcome, temporal split, XGBoost settings, native missing
values, and seed as Gate 1 (`posthoc_v4_gate1.fit_predict`). Test-set paired bootstrap
(1,000 resamples, seed 42; `info_ceiling.paired_boot`).

## Analyses
- **G1 (this analysis's primary).** Patients in the ICU at the prediction time: B' versus A',
  delta AUROC and delta AUPRC; classified with the Gate 1 rule (open if delta AUROC >= 0.010 with
  95% CI excluding 0; closed if upper limit < 0.010; inconclusive otherwise).
- **G2.** In the ICU: A' versus A (what blood gases add to the base model).
- **G3.** In the ICU: B' versus B (what blood gases add to the dynamics model).
- **G4.** All eligible patients: B' versus A', classified as G1.
Norepinephrine is not analyzed.

## Interpretation rules (fixed now)
- The primary Gate 1 classification (model A's features, in the ICU) is unchanged whatever G1 shows.
- G1 and G2 are reported in one main-text sentence whatever their result, and all four in the
  Supplement.
- If G1 is open: the main text states that with blood gases in both models the trajectory added
  information among patients in the ICU. If G1 is closed or inconclusive: it states that it did
  not demonstrably add information.
- If G2's CI excludes zero: the main text states that the explained model omitted informative
  variables (blood gases), as a limitation of model A.

## Code
`src/pipeline_v2/posthoc_bg_models.py` (hashed with this plan). Output
`data_v2/v4/posthoc_bg_models.json` (aggregate only), copied to `results_v2/v4/`.
