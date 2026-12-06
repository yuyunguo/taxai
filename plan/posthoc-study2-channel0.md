# Post hoc analysis plan: channel 0, the trajectory signal in the chart as rendered

Written 2026-12-06, after the Study 2 analysis and the calendar-period sensitivity analysis (plan/posthoc-study2-period.md). Hashed before any of the quantities below is computed. No model has been fitted on chart-derived features before this plan.

## Question
Model B's dynamics features are computed from the raw 24-hour record. The explainers read a chart that thins that record:
- at most one value per laboratory test per hour (the last), rounded to 2 decimals;
- vital signs as 2-hour medians, rounded to 1 decimal;
- one blood-pressure source (arterial if any arterial mean is charted, else non-invasive), systolic and mean only.

If the residual signal model B finds lies in what the chart removes (charting frequency, exact timing, diastolic pressure), the loss lies in the representation, not in the explainer's inference. Channel 0 asks how much of model B's gain over model A survives when the dynamics features are computed only from the chart as rendered.

## Model B_chart
- Same base features as model A, plus `dynamics_features` (src.pipeline_v2.info_ceiling, unchanged) computed on chart-thinned events.
- **Labs:** FEATURE_LABS events; within each patient, test and clock hour, keep the last value; round to 2 decimals (src.pipeline_v2.timeline_v3.chart_events rule).
- **Vitals:** apply the chart's blood-pressure source rule. Keep heart rate, respiratory rate, SpO2, temperature, and the chosen source's systolic and mean. Bin into 2-hour bins with t = bin start and value = bin median, rounded to 1 decimal. Labels keep their source names so that `dynamics_features` sees them; features for vitals not shown are missing.
- **Fit:** cross-fitted exactly as models A and B: refined in-ICU population (src.study2.population.refined_population), folds = the five anchor-year groups, seeds 0–4 averaged, clipped to [1e-6, 1 − 1e-6].
- **Fidelity check, before any result:** for 200 random patients of the refined population (seed 42), the thinned lab and vital events must equal those of `chart_events` on the shared labels (label, time and value). The check reports the match rate. Below 99% stops the analysis and is reported as such.

## Estimands
**Primary (population level; refined in-ICU population, 22,472 patients, 778 events):**
- AUROC of the cross-fitted model A, model B and model B_chart.
- Paired differences with 1,000 case-level bootstrap resamples (seed 42), 95% percentile intervals:
  - G_chart = B_chart − A;
  - G_B = B − A;
  - L = B − B_chart, the representation loss.
- Retained fraction R = G_chart / G_B on the same resamples, as a percentile interval; resamples with G_B ≤ 0 are kept, and the share of them is reported.

**Secondary (Study 2 sample, n = 776; and 2008–2016 only, n = 638):**
- With the production held-out procedure (src.study2.analyze._held_out_scores, five shared stratified folds, seed 42), model A plus logit(B_chart) against model A, and model A plus logit(model B) against model A plus logit(B_chart). Paired 95% intervals.
- Production T1 (Firth LR) for logit(B_chart) beyond model A.

## Interpretation (fixed before computation; primary estimands)
- **Chart retains the signal:** the G_chart interval excludes 0 and the L interval includes 0. The localization of the loss at the explainer stands, under this representation.
- **Chart loses the signal:** the L interval excludes 0 and the G_chart interval includes 0. The loss is in the representation; a better explainer could not recover it from this chart.
- **Partial:** both intervals exclude 0. Report R; the loss is shared between representation and explainer.
- **Unresolved:** neither interval excludes 0.

The secondary estimands are descriptive. B_chart is one statistical extraction from the chart text. The chart also shows medications, imaging references, four blood gases and the summary, which B_chart does not use. B_chart therefore bounds what the chart's labs and vitals carry, not everything a reader could take from the chart.

Output: aggregate JSON only (data_v2/study2/posthoc_channel0.json on the workstation; copy to results_v2/study2/).
