# Results: cross-fitted Gate 1, refined in-ICU cohort (plan/posthoc-crossfit-refined.md)

Run 2026-12-04 (hashed 08:51:50 EST; code hashes verified on the workstation). Output
`results_v2/v4/posthoc_crossfit.json` (aggregate only). No deviations.

Exclusions from 26,577 in ICU (808 events): limiting code status 750 (7 events); neuro intermediate
or step-down 3,389 (23 events); 34 in both. Refined: 22,472 (778 events).

| Cohort | n (events) | AUROC A -> B | Delta AUROC [95% CI] | Delta AUPRC [95% CI] | Per repeat | Per period | Rule |
|---|---|---|---|---|---|---|---|
| Refined (P) | 22,472 (778) | 0.767 -> 0.781 | +0.014 [0.005, 0.025] | +0.066 [0.043, 0.089] | 0.005 to 0.025 | 0.010 to 0.027 | Open |
| Unrefined (S1) | 26,577 (808) | 0.775 -> 0.789 | +0.014 [0.006, 0.023] | +0.060 [0.040, 0.083] | 0.012 to 0.020 | 0.010 to 0.022 | Open |

Classification under the fixed rules: P open -> the text states that, with all events, the
trajectory added information among patients still in the ICU (post hoc).

Reading: a small, consistent gain (every period, every repeat). The refinement changed nothing.
The lower CI limit (0.005) is below the 0.010 margin, so a gain of at least 0.010 is not
established; the point estimate is just above it. AUPRC rises by more than half (0.116 to 0.182).
