# Study 2 step 0 results (plan/study2-step0-feasibility.md)

Run 2026-12-04 (hashed 09:43:14 EST; code hash verified on the workstation).
`results_v2/v4/study2_feasibility.json` (aggregate only). No deviations.

Population (in ICU, refined): 22,472 patients, 778 events; 92.7% LOW under cross-fitted model A.

## Calibration set (2017-2022, LOW stratum; 6,128 patients, 179 events)
| Readout | AUROC [95% CI] |
|---|---|
| C1 rebuilt rule control (pB > pA) | 0.560 [0.523, 0.597] |
| C2 best ternary verdict from model B | 0.573 [0.533, 0.613] |
| C3 model B probability | 0.752 [0.719, 0.784] |
| C3 model A probability | 0.743 [0.708, 0.778] |
| pB minus pA | +0.009 [-0.014, 0.035] |
| C4 logit(pB) beyond logit(pA), LR test | chi2 40.5, p 2e-10 (coef 0.83) |
Enriched 1:1 (358 cases): C1 0.559 [0.509, 0.610]; C2 0.571; C4 LR 12.4, p 0.0004.

## Reserve (2008-2016), counts only
15,817 patients; 14,707 LOW; **379 LOW events**; 146 HIGH events; 0 in any Study 1 sample.

## Power
- C1 CI excluding 0.5 with 90% power: 480 events needed; with the 379 available, power is 0.82.
- C3: 20 events. Paired difference of 0.05: 1,030 events (zero-correlation bound).

## Classification under the fixed rules
- Rule 1 requires C1 above chance (met) and >= 480 reserve LOW events (not met: 379).
- Rule 2 applies when C1 does not exceed chance but C3 does (not triggered: C1 does exceed chance).
- Rule 3 (C3 not above chance) not triggered.
- **Gap:** the rules did not anticipate "C1 above chance but the reserve too small for 90% power".
  Recorded as such; the resolution is an author decision documented before registration.

## Reading
1. Even a perfect three-way use of model B's information reaches only 0.573 among LOW patients at
   risk. Any absolute verdict threshold near 0.60 is unattainable; Study 1's H1 threshold could not
   have been met by any explainer in this population (Study 1 limitation).
2. Model B's probability carries information beyond model A that the instrument detects strongly
   (LR p 2e-10), although AUROC barely differs. The base model already recalibrates logit(pA)
   linearly, so this is information beyond pA that the ranking metric barely registers.
3. Proposed resolution (author decision): probability readout (C1b, prediction hidden) primary,
   tested for added information beyond logit(pA), with model B's probability as the validity
   control; verdict secondary with 379 events (82% power for its control). Rationale: the verdict
   format caps transmission at 0.573 even for a perfect transmitter (the situation rule 2 was
   written for), and the probability-scale control is well powered.
