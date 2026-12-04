# Results: Gate 1 with blood gases in models A and B (plan/posthoc-bg-models.md)

Run 2026-12-03 23:39-23:40 EST on the workstation; code hash verified (a37174…). Output
`results_v2/v4/posthoc_bg_models.json` (aggregate only). No deviations from the plan.
Features: A 209, A' 241 (+32 BG aggregates), B 425, B' 493 (+32 BG aggregates, +36 BG dynamics).

| Analysis | n (events) | AUROC | Delta AUROC [95% CI] | Delta AUPRC [95% CI] | Gate 1 rule |
|---|---|---|---|---|---|
| G1 in ICU, B' vs A' | 3,875 (119) | 0.768 -> 0.808 | +0.040 [0.012, 0.072] | +0.029 [-0.023, 0.092] | Open |
| G2 in ICU, A' vs A | 3,875 (119) | 0.776 -> 0.768 | -0.009 [-0.033, 0.015] | +0.022 [-0.004, 0.061] | (n/a) |
| G3 in ICU, B' vs B | 3,875 (119) | 0.798 -> 0.808 | +0.010 [-0.017, 0.037] | +0.009 [-0.017, 0.033] | (n/a) |
| G4 all eligible, B' vs A' | 4,774 (119) | 0.771 -> 0.837 | +0.066 [0.037, 0.095] | +0.039 [-0.002, 0.092] | Open |

Reference (primary, model A's features, in ICU): +0.022 [-0.007, 0.050], inconclusive.

## Classification under the fixed rules
- Primary Gate 1 unchanged (inconclusive).
- G1 open: the main text states that with blood gases in both models the trajectory added
  information among patients in the ICU.
- G2 CI includes zero: no limitation sentence that model A omitted informative variables;
  blood gases did not detectably improve model A.

## Reading
- G1 vs primary: the gain rose from +0.022 to +0.040 because A' fell (0.776 -> 0.768) and B' rose
  (0.798 -> 0.808), each within refit noise (G2, G3 CIs include zero). The two estimates are
  compatible; the in-ICU trajectory gain is small (about 0.02 to 0.04) and its classification
  depends on the feature specification.
- AUPRC gain in G1 is not distinguishable from zero.
