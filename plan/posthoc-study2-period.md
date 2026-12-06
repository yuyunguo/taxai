# Post hoc analysis plan: calendar period in the Study 2 sample

Written 2026-12-06, after the Study 2 analysis of 5 December 2026. Hashed before any of the analyses below is computed. Only results that already exist are inspected beforehand: the aggregate period-by-outcome counts and the model A/B AUROCs by period (results_v2/study2/period_check.json). No explainer readout has been examined by period.

## Why
The Study 2 sample took all 388 remaining LOW-label events and 388 random non-events from the refined in-ICU pool, after excluding the 297 pool patients already explained in Study 1. Study 1 used 170 of the 179 LOW events from 2017–2022. As a result:
- Study 2 events are 379/388 (98%) from 2008–2016;
- Study 2 non-events are 259/388 (67%) from 2008–2016 and 129 (33%) from 2017–2022.

Calendar period is therefore associated with the outcome in the sample by construction. Any readout that encodes period (charting density, format, or the analyzer's period-specific calibration) can gain or lose discrimination for reasons unrelated to the patient's risk.

## Analyses (all on the workstation; aggregate output only)
Period means MIMIC-IV `anchor_year_group` (five groups).

**P1. Restricted sample (primary sensitivity).**
- Patients from 2008–2016 only: n = 638, 379 events.
- Run the production `src.study2.analyze.analyze()` unchanged on this subset: same config, readouts and matched arm. This includes:
  - validity gates;
  - T1 (Firth LR, Holm across 7 explainers per readout);
  - T2 (simultaneous 1 − 0.05/7 interval);
  - classification;
  - held-out gain over model A (linear and spline);
  - the frontier and shown-minus-hidden contrasts.
- The 2017–2022 patients (138, 9 events) cannot be analyzed alone; they are reported as counts only.

**P2. Period-adjusted T1 (full sample, n = 776).**
- The production T1 likelihood-ratio test is repeated with four period indicators (reference 2008–2010) added to both the null and the full Firth design.
- The null is constrained within the full design using the same Jeffreys penalty, and the readout is standardized as in the production T1.
- Holm across 7 explainers within each readout.
- The analyzer validity gate (logit model B) is tested the same way.

**P3. Era detectability (descriptive).**
- Among the 388 non-events only, the AUROC of each readout for distinguishing 2017–2022 from 2008–2016, with a 95% bootstrap CI.
- The same is computed for logit(model A) and logit(model B).
- Using non-events only removes the outcome. This shows whether a readout could carry period, the route by which the imbalance could bias it.

Settings: n_boot = 1000, seed 42, the same as production; missing-value rules as in production.

## Decision rule (fixed before computation)
- The full-sample Study 2 results remain the reported primary results whatever P1–P3 show. P1–P3 are sensitivity analyses and will be reported in the Supplement, with one sentence in Results and the imbalance disclosed in Methods and Limitations.
- **Robust:** for every readout, the P1 classification equals the full-sample classification (transmits / fails to transmit / indeterminate), and the set of P2 Holm rejections equals the full-sample set (currently empty).
- **Not robust:** any change in classification or rejection. In that case the main text states the change and qualifies every claim that depends on it, and the change is reported to the authors before any wording is altered.
- The validity gate failing in P1 or P2 makes the dependent classifications uninterpretable in that analysis, which will be stated as such.
- P3 is descriptive and has no decision rule. A readout whose non-event period AUROC CI excludes 0.5 is flagged as able to carry period.
