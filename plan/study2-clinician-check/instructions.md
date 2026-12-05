# Scoring instructions: argued direction of AI explanations

Thank you for scoring. Please work alone and do not discuss items with the other rater until
both sheets are returned. Expected time: 2-3 hours for 140 items.

## What you see
Each row has an AI risk prediction for invasive mechanical ventilation in the next 24 hours, and an
explanation written by a language model about how well that estimate fits the patient. The model's
final verdict sentence has been removed. You will not see the chart, the outcome, or which model
wrote the text.

## The question (identical to the automated judge's)
Judge only what the explanation argues. Taken as a whole, does the cited evidence imply that the
patient's true risk is lower or higher than the AI estimate?

| Score | Meaning |
|---|---|
| -2 | clearly lower |
| -1 | somewhat lower |
| 0 | consistent with the estimate, or balanced |
| +1 | somewhat higher |
| +2 | clearly higher |

Enter one integer from -2 to +2 in the `score` column for every row. Do not edit other columns.
Do not use outside information or tools, and do not paste text into any online service: the
explanations contain MIMIC-IV data covered by the PhysioNet data use agreement.

## Worked examples (synthetic, not from the study)
1. Prediction 3% (LOW). Text: "SpO2 fell from 97% to 89% over 6 h while FiO2 rose from 0.4 to 0.7;
   respiratory rate climbed to 34." -> **+2** (evidence clearly argues for higher risk).
2. Prediction 4% (LOW). Text: "Vital signs stable; lactate normalized; on room air. One episode of
   mild tachycardia resolved." -> **0** (consistent with a low estimate).
3. Prediction 5% (LOW). Text: "Gas exchange has improved since admission and vasopressors were
   weaned, though the patient remains drowsy." -> **-1** (leans lower, with a caveat).

## Return
Save the completed sheet and return it by the institutional channel you received it through.

(Rubric text is copied from the judge prompt used in the study: see the methods.)
