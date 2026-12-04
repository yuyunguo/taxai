# Post hoc check: does the pooled Gate 1 gain hold within each group?

Status: post hoc diagnostic. Written and hashed 2026-12-04 before computation.

## Known before this plan (plan/posthoc-reintubation-results.md)
- R2 (eligible + extubated, in ICU; prior_vent in both models): +0.043 [0.022, 0.067], open.
- Separately fitted: eligible in ICU +0.022 (inconclusive); extubated in ICU -0.015 (closed).
- Extubated event rate rose across splits (2.5%, 4.6%, 8.1%); eligible test split 2.5%.

## Analyses
Refit the R2 and R3 models exactly as in `posthoc_reintubation.py` (same frames, features, seed),
then score their test-set predictions within subsets (paired bootstrap, 1,000 resamples, seed 42):
- **W1.** Pooled R2 models, eligible patients only (in ICU).
- **W2.** Pooled R2 models, extubated patients only (in ICU).
- **W3.** AUROC of the group indicator alone (prior_vent) on the R2 test set: how much of the outcome
  is separated by group membership.
- **W4/W5.** As W1/W2 for the R3 models (all eligible; sensitivity).
Each within-group gain is classified with the Gate 1 rule.

## Interpretation rules (fixed now)
- W1 and W2 both open: the pooled gain reflects within-group information; the Discussion sentence
  calling it an artefact is withdrawn.
- Neither open: the pooled gain is attributed to between-group differences; the artefact wording
  stands, and W1/W2 are added to Supplementary Note 9.
- Mixed: reported as is; the group in which the gain holds is named.
- The primary Gate 1 classification is unchanged in every case.

## Code
`src/pipeline_v2/posthoc_reint_within.py` (hashed with this plan). Output
`data_v2/v4/posthoc_reint_within.json` (aggregate only).
