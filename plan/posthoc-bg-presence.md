# Post hoc analysis: blood-gas presence as a trivial baseline in the Gate 2 sample (C137 follow-up)

Status: post hoc. Written and hashed 2026-12-03 before the analyses below were computed.

## What was already known before this plan
An unplanned descriptive count (aggregate only) found that in the registered Gate 2 LOW sample,
136 of 200 events and 102 of 200 non-events had at least one blood-gas value (pH, pCO2, base
excess, or calculated total CO2) in the explainer input; in HIGH, 53 of 58 and 51 of 58. The
implied point estimate of the B1 AUROC (about 0.585) is therefore already known. Its confidence
intervals, B2, and the secondary analyses below have not been computed.

## Rationale
Models A and B do not use blood gases; the explainers saw them (both conditions; PO2 withheld).
Whether a blood gas was drawn at all may separate outcomes. If it does in patients who could
have the outcome recorded, a trivial indicator available to every explainer outperformed their
verdicts. Patients already out of the ICU (37 LOW non-events; plan/posthoc-c133-icu-exit.md)
likely had no blood gases drawn, so the indicator may instead reflect ICU exit.

## Definitions
- `bg_any` = 1 if the explainer input for the case contains at least one value of pH, pCO2,
  base excess, or calculated total CO2 (trajectory events before the prediction time,
  `trajectories_{test,val}_v3.pkl`, as used by `gate2_v4._inputs`), else 0.
- `bg_count` = number of such values in the input.
- `icu_exit` as in plan/posthoc-c133-icu-exit.md (`posthoc_c133.icu_exit_ids`).

## Analyses (registered `boot_auroc`: 1,000 resamples, seed as registered, 95% and 99% CIs)
- **B1.** AUROC of `bg_any` in the full registered LOW sample (n = 400).
- **B2 (primary).** AUROC of `bg_any` in the LOW sample without `icu_exit` cases.
- **B3.** As B2 for `bg_count`.
- **B4.** In the B2 sample, paired AUROC difference `bg_any` minus the rule control, and
  `bg_any` minus each explainer's TAXAI verdict score (registered SCORE mapping).
- **B5.** Descriptive: share of `icu_exit` LOW non-events with `bg_any` = 1; AUROC of `bg_any`
  in HIGH (all cases).

## Interpretation rules (fixed now)
- If the B2 95% CI lower limit exceeds 0.5: the manuscript may state (pending author approval)
  that a trivial indicator available to the explainers, whether any blood gas had been drawn,
  discriminated outcomes (AUROC, CI), and that no explainer matched it. Reported in
  Supplementary Note 9 and one main-text sentence.
- If B1 excludes 0.5 but B2 does not: the indicator's signal depended on patients already out of
  the ICU; reported in Supplementary Note 9 only, as a further instance of that artefact.
- If neither excludes 0.5: Supplementary Note 9 only.
- No registered result is altered; all results are labelled post hoc.

## Code
`src/pipeline_v2/posthoc_bg.py` (hashed with this plan). Output: `data_v2/v4/posthoc_bg.json`
(aggregate only), copied to `results_v2/v4/posthoc_bg.json`.
