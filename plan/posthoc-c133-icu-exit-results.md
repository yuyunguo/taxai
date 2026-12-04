# Results: post hoc C133 sensitivity (spec plan/posthoc-c133-icu-exit.md, hashed 2026-12-03 21:59:34 EST)

Run 2026-12-03 22:02–22:05 EST on the workstation; log `~/workspace/taxai_v2/logs/posthoc_c133.log`;
aggregate output `results_v2/v4/posthoc_c133.json`. No deviations from the spec.

## Ventilation Gate 1
| Analysis | n test (events) | AUROC A | AUROC B | ΔAUROC [95% CI] | ΔAUPRC [95% CI] | Status |
|---|---|---|---|---|---|---|
| Published (full eligible cohort) | 4,774 (119) | 0.769 | 0.835 | +0.066 [0.037, 0.095] | +0.046 [0.0003, 0.095] | Open |
| S1 restricted, refit (primary sensitivity) | 3,875 (119) | 0.776 | 0.798 | **+0.022 [−0.007, 0.050]** | +0.043 [0.005, 0.095] | **Inconclusive** |
| S2 full-cohort models, restricted evaluation | 3,875 (119) | 0.736 | 0.801 | +0.065 [0.032, 0.098] | +0.046 [0.001, 0.091] | Open |

S1 ablation (gain over A): value +0.016 [−0.010, 0.041]; process +0.029 [0.005, 0.056]; permuted −0.026 [−0.047, −0.005].

Rule outcomes (fixed in spec):
- S1 not open → **main text must state that the Gate 1 result depended on including patients already out of the ICU.**
- Process gain in S1 (+0.029) is 54% of its full-cohort value (+0.053): not below half, so the ICU-exit
  attribution statement is not triggered. P5 re-applied in S1: process recovers ≥ half of B's gain with CI
  excluding 0 (yes); value does not (CI includes 0).
- S2 vs S1: model A fitted on the full cohort ranks in-ICU patients worse (0.736) than model A fitted on
  in-ICU patients (0.776); much of the published B − A gain is B compensating for A trained with structural
  non-events.

## Gate 2 (registered LOW sample minus 37 ICU-exit non-events; n = 363, 200 events)
- Model A 0.727 [0.676, 0.775]; model B 0.748 [0.699, 0.796]; B − A +0.021 [−0.017, 0.055] (was +0.036 [0.004, 0.068]).
- **Rule control 0.540 [0.485, 0.588]: interval now includes 0.5** (was 0.580 [0.530, 0.627]).
- H1 classifications: **all five TAXAI verdicts remain closed** (0.495–0.531); no classification changed.
- Firth (P4 rule): gpt-oss:20b TAXAI and qwen2.5:14b Static LLM still meet the criterion; **qwen2.5:14b TAXAI now also
  meets it** (p = 0.010).

## Norepinephrine (S4)
+0.007 [−0.027, 0.043], inconclusive (unchanged).

## Implication
The premise "the trajectory held recoverable information that model A missed" for ventilation rests largely
on patients who could not be events. In the at-risk population (in the ICU at prediction time), Gate 1 is
inconclusive and the positive control loses its above-chance signal. The registered Gate 2 closures stand,
but they no longer test explainers where signal is shown to exist.
