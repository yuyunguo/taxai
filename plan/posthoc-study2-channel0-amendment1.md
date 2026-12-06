# Amendment 1 to plan/posthoc-study2-channel0.md (plan hash 8fb32688…d1b8)

Written 2026-12-06, after the first run stopped at the fidelity check and before any model was fitted on chart-derived features. No AUROC, gain, or outcome-related quantity has been computed.

## What happened
The fidelity check matched 196 of 200 patients (0.980 < 0.99), and the analysis stopped as the plan requires. An aggregate diagnosis (no identifiers or values viewed) found:
- all mismatches were temperature: 6 of 1,286 two-hour temperature bins, in 4 patients;
- each was a bin whose raw median lies exactly on a .x5 boundary; the difference was 0.1 °C;
- cause: the reimplementation rounded with pandas `.round()` (round half to even on the binary value), whereas the chart uses Python `round(float(x), n)`.

## Change
Thinned lab and vital values are rounded element-wise with Python `round(float(x), n)` (n = 2 for labs, 1 for vitals), the chart's own rule. Nothing else changes: the threshold (99%), the 200-patient check sample (seed 42), the estimands, and the interpretation rules all stand.

The rerun reports the fidelity match rate of the corrected implementation. The first run's 0.980 is recorded here.
