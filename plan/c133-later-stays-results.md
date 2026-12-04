# C133 follow-up: ventilation in a later ICU stay within the window (descriptive counts)

Run 2026-12-03 on the workstation (`src/pipeline_v2/c133_later_stays.py`; aggregate only,
`results_v2/v4/c133_later_stays.json`). No model; not hashed (counts, as c133_counts).

| Ventilation-eligible patients | n | Other ICU stay overlapping window | Ventilated in a later stay in window | Counted (index stay) |
|---|---|---|---|---|
| Left the ICU before prediction | 7,915 | 479 | 65 | 0 |
| In the ICU at prediction | 26,577 | 269 | 65 | 808 |
| Test, left | 899 | 77 | 7 | 0 |
| Test, in ICU | 3,875 | 49 | 8 | 119 |

- Hospital-wide (any ICU stay) definition: 938 events, of which 130 (14%) are not counted by the
  index-stay outcome; 65 among patients already out of the ICU (0.8% of them), 65 among patients
  in the ICU who left and were ventilated in a new stay within 24 h.
- Registered Gate 2 sample: none of the 37 out-of-ICU LOW non-events was ventilated in a later
  stay. One other LOW non-event (in the ICU at prediction) was; 1 of 400 labels would change
  under the hospital-wide definition. HIGH: none.
- Note: "other ICU stay overlapping window" (stay with intime <= pred + 24 h and outtime > pred)
  differs from the earlier 527 (later stay starting after index outtime and by pred + 24 h).

Implications for text: the out-of-ICU patients were not events by definition, but some were
ventilated (65); "the only patients whose ventilation was recorded" should read "counted".
Limitation can be quantified (130 of 938; 1 of 400 Gate 2 labels).
