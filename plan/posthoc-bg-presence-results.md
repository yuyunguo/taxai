# Results: blood-gas presence baseline (plan/posthoc-bg-presence.md)

Run 2026-12-03 23:03 EST on the workstation; code hash verified (c03aa3…). Output
`results_v2/v4/posthoc_bg.json` (aggregate only). No deviations from the plan.

| Analysis | n (events) | AUROC [95% CI] |
|---|---|---|
| B1 `bg_any`, LOW, all | 400 (200) | 0.585 [0.537, 0.635] |
| **B2 `bg_any`, LOW, in ICU (primary)** | 363 (200) | **0.576 [0.527, 0.628]** |
| B3 `bg_count`, LOW, in ICU | 363 (200) | 0.582 [0.527, 0.639] |
| B5 `bg_any`, HIGH, all | 116 (58) | 0.517 [0.461, 0.572] |

B2 counts: blood gas present in 136/200 events vs 86/163 non-events.
B5: 16 of the 37 out-of-ICU LOW non-events had a blood gas (43%, vs 53% of in-ICU non-events),
so the signal is not an ICU-exit artefact.

B4, paired difference `bg_any` minus verdict AUROC (in ICU, TAXAI condition):

| Comparator | Difference [95% CI] |
|---|---|
| Rule control | +0.036 [−0.037, 0.113] |
| qwen2.5:14b | +0.060 [−0.001, 0.124] |
| qwen2.5:32b | +0.045 [−0.006, 0.094] |
| qwen2.5:72b | +0.074 [0.024, 0.125] |
| gemma3:27b | +0.082 [0.010, 0.152] |
| gpt-oss:20b | +0.064 [0.014, 0.118] |

## Classification under the fixed rules
B2's 95% CI excludes 0.5, so rule 1 applies: the manuscript may state (pending author approval)
that whether any blood gas had been drawn discriminated outcomes among low-risk patients still
in the ICU (AUROC 0.576, 0.527 to 0.628), and that it exceeded every explainer's verdict AUROC,
by a margin whose CI excluded zero for three of the five. No signal in HIGH.

## Implications
- The explainers had in front of them a measurement-process cue that the risk model lacked and
  that carried outcome information; none used it to match a one-line rule.
- Models A and B (and therefore Gate 1) omitted this cue. Gate 1 bounds the information in the
  25 modelled variables only.
