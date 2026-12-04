# Results: pooled reintubation models scored within groups (plan/posthoc-reint-within.md)

Run 2026-12-04 (hashed 00:25:39 EST; code hash verified 992876…); `results_v2/v4/posthoc_reint_within.json`.
No deviations. Classification under the fixed rules: **mixed** (open among eligible, inconclusive
among extubated).

| Pooled models scored within (test) | n (events) | AUROC A -> B | Delta [95% CI] | Rule |
|---|---|---|---|---|
| R2 eligible, in ICU | 3,875 (119) | 0.756 -> 0.811 | +0.055 [0.025, 0.088] | Open |
| R2 extubated, in ICU | 1,182 (100) | 0.802 -> 0.810 | +0.007 [-0.021, 0.037] | Inconclusive |
| R3 eligible, all | 4,774 (119) | 0.770 -> 0.832 | +0.062 [0.032, 0.091] | Open |
| R3 extubated, all | 1,239 (100) | 0.820 -> 0.807 | -0.013 [-0.043, 0.015] | Inconclusive |
Group indicator alone: AUROC 0.617 (R2), 0.630 (R3).

Reading: the earlier statement that the pooled gain appeared in neither group was wrong (it compared
separately fitted models). Among eligible patients the pooled gain reflects model A falling
(0.776 separately fitted -> 0.756 pooled) and model B rising (0.798 -> 0.811). Model B is stable
(0.798 to 0.811) across every in-ICU variant; model A varies (0.736 to 0.776). Gate 1's instability
for ventilation lies mostly in the reference model.
