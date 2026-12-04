# Post hoc: cross-fitted Gate 1 for ventilation in a clinically refined in-ICU cohort

Status: post hoc. Written and hashed 2026-12-04 before computation. Refinements chosen by the author
from a descriptive profile (plan/cohort-profile-results.md) with no model results by subgroup.

## Known before this plan
- Single-split in-ICU Gate 1 (test split, 119 events): +0.022 [-0.007, 0.050], inconclusive;
  +0.040 with blood gases in both models; pooled-with-extubated models scored among eligible +0.055.
- Model B ranged 0.798 to 0.811 across in-ICU variants; model A 0.736 to 0.776.
- Event rates: 3.1% / 2.8% / 3.1% across train / validation / test (in ICU).

## Cohort
Ventilation-eligible patients still in the ICU at the prediction time (26,577; 808 events), excluding:
1. Latest code status charted at or before the prediction time in LIMITING
   ("DNR / DNI", "DNI (do not intubate)", "Comfort measures only"; as in posthoc_v4_gate1.py).
2. First care unit "Neuro Intermediate" or "Neuro Stepdown" (intermediate care).
Expected about 22,450 patients and about 778 events (from the profile; exact counts reported).

## Design
- Features: model A (209 aggregates) and model B (A + 216 dynamics), as in the primary Gate 1.
- Folds: the five anchor-year groups (2008-10, 2011-13, 2014-16, 2017-19, 2020-22). Each group is
  predicted by models trained on the other four; 15% of the training patients (stratified,
  seeded) are held out for early stopping. Training includes later periods for earlier folds; the
  estimand is information content, not deployment performance.
- Repeats: five (seeds 0-4; model random_state and early-stopping split). Each patient's
  out-of-fold probability is averaged over repeats for each model.
- XGBoost settings otherwise as ModelConfig.

## Estimates
- **P (primary).** Refined cohort: delta AUROC (B - A) on averaged out-of-fold predictions of all
  patients; paired bootstrap 95% CI (1,000 resamples, seed 42). Also delta AUPRC.
- **P-spread.** Delta AUROC per repeat (min, max) and per fold (mean over repeats).
- **S1.** Same design in the unrefined in-ICU cohort (separates the effect of refinement from that
  of cross-fitting).
- Gate 1 rule: open if delta AUROC >= 0.010 with 95% CI excluding 0; closed if upper limit < 0.010;
  inconclusive otherwise.

## Interpretation rules (fixed now)
- P is reported in Results whatever its value, with S1, and listed in Supplementary Note 9.
- If P is open, the text states that, with all events used, the trajectory added information among
  patients still in the ICU (post hoc). If inconclusive or closed, it states that the added
  information was not demonstrated even with all events.
- The registered Gate 2 results are unaffected in every case. Changes to the abstract or title
  follow author approval.
- The bootstrap CI does not include training variance; the per-repeat spread is reported beside it.

## Code
`src/pipeline_v2/posthoc_crossfit.py` (hashed with this plan). Output
`data_v2/v4/posthoc_crossfit.json` (aggregate only).
