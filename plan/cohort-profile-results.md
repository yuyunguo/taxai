# Descriptive profile of the ventilation-eligible cohort, in ICU (phase 1; no models)

Run 2026-12-04 (`src/pipeline_v2/cohort_profile.py`; `results_v2/v4/cohort_profile.json`, aggregate only).
Reproduces 34,492 eligible / 808 events; in ICU 26,577 / 808 (3.0%).

| Factor (at the prediction time) | Group | n | Events | Rate |
|---|---|---|---|---|
| Code status (latest charted) | Not charted | 17,477 | 524 | 3.0% |
| | Full code | 8,202 | 274 | 3.3% |
| | DNI (incl. DNR/DNI) | 727 | 7 | 1.0% |
| | DNR only | 148 | 3 | 2.0% |
| | Comfort measures only | 23 | 0 | 0% |
| Respiratory support (within 2 h before) | None charted | 15,215 | 318 | 2.1% |
| | Supplemental oxygen | 10,654 | 417 | 3.9% |
| | High-flow nasal cannula | 505 | 57 | 11.3% |
| | Non-invasive ventilation | 203 | 16 | 7.9% |
| First care unit | Neuro Intermediate + Neuro Stepdown | 3,389 | 23 | 0.7% |
| | Other units | 23,188 | 785 | 3.4% |
| Split | train / val / test | 17,223 / 5,479 / 3,875 | 538 / 151 / 119 | 3.1 / 2.8 / 3.1% |

Events (808): start within 1 h of the prediction time 62, 1-2 h 62, 2-6 h 154, 6-12 h 175,
12-24 h 355. Episode duration < 2 h 12, 2-6 h 69, 6-24 h 311, >= 24 h 416.

Reading: no temporal drift in the eligible cohort (unlike the extubated group). Code-status limits
are few (898 patients, 10 events) and code status is uncharted for 66%. Intermediate (step-down)
units contribute 13% of patients but 3% of events. Patients on any respiratory support hold 61% of
events (490 of 808) in 43% of patients.
