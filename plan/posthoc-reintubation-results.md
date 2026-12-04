# Results: patients extubated before the prediction time (plan/posthoc-reintubation.md)

Run 2026-12-04 00:12 EST on the workstation; code hash verified (781ba5…). Output
`results_v2/v4/posthoc_reintubation.json` (aggregate only). No deviations from the plan.

R0. Extubated before the prediction time (no tracheostomy, no episode continuing past it): 10,743;
375 new invasive-ventilation episodes in the 24-h window (3.5%). In the ICU: 10,040 (375 events).
By split (all): train 185/7,543 (2.5%), validation 90/1,961 (4.6%), test 100/1,239 (8.1%).
For comparison, eligible patients in the test split: 119/4,774 (2.5%; 219 pooled test events minus 100 extubated); train and validation rates not computed. The tripling over time is
specific to this group and may reflect documentation (new derived-table episodes) rather than
reintubation; not resolved here.

| Analysis (test set) | n (events) | AUROC A -> B | Delta AUROC [95% CI] | Delta AUPRC [95% CI] | Gate 1 rule |
|---|---|---|---|---|---|
| R1 extubated, in ICU | 1,182 (100) | 0.824 -> 0.809 | -0.015 [-0.038, 0.009] | +0.006 [-0.051, 0.064] | Closed |
| R2 eligible + extubated, in ICU (+ prior_vent in both) | 5,057 (219) | 0.780 -> 0.823 | +0.043 [0.022, 0.067] | +0.063 [0.031, 0.105] | Open |
| R3 as R2, all eligible | 6,013 (219) | 0.803 -> 0.839 | +0.036 [0.014, 0.055] | +0.023 [-0.006, 0.054] | Open |

Reference: currently eligible, in ICU (primary): +0.022 [-0.007, 0.050], inconclusive.

## Classification under the fixed rules
- Primary Gate 1 unchanged.
- R1 closed: the trajectory did not add information about reintubation among extubated patients
  (model A alone: 0.824).
- R2 open: reported in the main text as fixed in the plan.

## Reading
- The pooled gain (+0.043) exceeds the gain in either group alone (+0.022, -0.015). Pooling two
  groups with different event rates, and an event rate that rose sharply over time in one of
  them, can create an apparent gain that neither group shows, as ICU exit did. It is not
  evidence of trajectory information within either group.
- The hypothesis that reintubation is where trajectories matter most was not supported.
