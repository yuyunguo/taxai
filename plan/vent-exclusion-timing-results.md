# Timing of ventilation among patients excluded from the ventilation task (descriptive)

Run 2026-12-04 on the workstation (`src/pipeline_v2/vent_exclusion_timing.py`; aggregate only,
`results_v2/v4/vent_exclusion_timing.json`). No model; not hashed (counts).

Excluded for invasive ventilation or tracheostomy starting by the prediction time: 20,204 of
54,696 (37%; matches 54,696 - 34,492).

| First start relative to ICU admission | All excluded | CVICU | Other units |
|---|---|---|---|
| At or before admission | 2,863 (14%) | 153 | 2,710 |
| 0 to 1 h | 5,636 (28%) | 705 | 4,931 |
| 1 to 6 h | 9,202 (46%) | 5,956 | 3,246 |
| 6 to 24 h | 2,503 (12%) | 966 | 1,537 |
| Ventilation ended by prediction time | 10,812 (54%) | 6,241 of 7,780 (80%) | 4,571 of 12,424 (37%) |

Median first start 1.6 h after ICU admission (IQR 0.2 to 3.8 h).

Reading:
- Most exclusions were ventilated on arrival or within hours (median 1.6 h); in the CVICU, 80%
  were extubated within 24 h, the pattern of planned post-operative ventilation. These are not
  deteriorating patients. The derived start time is the first charted ventilator setting, so
  arrival-intubated patients can appear to start up to several hours after admission.
- 2,503 began after the first 6 h: the group in which in-ICU deterioration most plausibly
  preceded intubation. They are about three times the 808 events counted in the following 24 h.
  A 24-h prediction time therefore excluded most within-day intubations of this kind.
- Supports a narrower statement than "the informative trajectories were removed".
