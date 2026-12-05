# Study 2: corrected confirmatory explainer-ceiling audit (design spec)

Status (2026-12-04): the revised design and analysis rules are recorded before Study 2 production.
File the revised OSF registration with dated changes. Study 1 (registered, OSF doi:10.17605/OSF.IO/HBWN6) stays reported in full.

## 1. What Study 2 corrects

| Study 1 flaw | Study 2 rule |
|---|---|
| Population included patients whose outcome could not be recorded | At-risk population only (section 2) |
| Fixed 0.60 threshold that the positive control could not reach | Primary endpoint relative to a validated control and to model A (section 6) |
| Positive control built from a full-cohort model B | Control built from in-ICU cross-fitted models; validity gate before any claim |
| Explainers only 14-72B, 72B at 3 bits | Adds large open-weight models on the private H100 cluster; 72B at 8 bits |
| Verdict sentence may hide what the text argues | Third readout: argued direction scored by a separate local judge |

## 2. Population and predictions
- Ventilation-eligible patients still in the index ICU stay at the prediction time (ICU admission +
  24 h); excluding latest code status at prediction time in {"DNR / DNI", "DNI (do not
  intubate)", "Comfort measures only"} and first care unit in {"Neuro Intermediate", "Neuro
  Stepdown"}. Outcome: invasive ventilation starting in the next 24 h within the index stay.
- Predictions: out-of-fold probabilities for model A (209 aggregates) and model B (+216 dynamics)
  from cross-fitting over the five anchor-year groups, five repeats (seeds 0-4) averaged. Model A's
  probability and label are the prediction shown to explainers.
- LOW label: pA < 0.0647 (Study 1 threshold). The prediction line states the threshold as in Study 1.

## 3. Sample
- All anchor-year groups, LOW stratum, excluding admissions from the Study 1
  explainer sample (`imv_sample.csv`). A workstation check by `subject_id` found zero overlap
  between 516 Study 1 patients and 776 Study 2 patients, with no duplicate Study 2 patients. Step 0 looked only at model outputs, never at explanations, so no explainer
  result can have shaped this choice.
- All eligible LOW events and as many non-events, drawn at random (seed 2026). Drawn 2026-12-04:
  388 events + 388 non-events (pool 20,538 LOW; 297 Study 1 cases excluded, about 170 of them
  events). Power for the verdict control: 0.84; the primary probability readout needs ~20 events.
- Outcomes and identifiers stay on the workstation. The cluster receives only a pseudonymous
  case_id, the prompt text, and nothing that encodes the outcome.

## 4. Explainers and conditions
- Continuity set (Study 1 explainers, same tags): qwen2.5:14b, qwen2.5:32b, gemma3:27b,
  gpt-oss:20b; qwen2.5:72b-instruct at q8_0 (replaces q3_K_M).
- Large open-weight additions: gpt-oss:120b and Qwen3.5-122B-A10B-FP8. The latter uses
  checkpoint revision `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`, vLLM 0.17.1, and four H100s
  on one node. Slurm job 45547 verified 10/10 parseable responses in each condition with no
  truncation. Reuse the tested text-only configuration, context 8192, a 512-token output cap,
  reasoning disabled in the chat template, eager execution and DeepGEMM warm-up skipped.
- Conditions for every explainer:
  - `taxai`: Study 1 registered prompt (EXPLAIN_IMV with summary + chart), verdict readout.
  - `elicit_no_pred`: Study 1 addendum prompt C1b (probability, prediction hidden).
  - `taxai_hint` (optional, if compute allows): taxai plus the hint line with the rebuilt pB.
- Inference: Ollama, temperature 0, seed 42, num_ctx 8192 (16384 for gpt-oss models),
  OLLAMA_NUM_PARALLEL=1. Every prompt and response logged append-only; nothing regenerated.

## 5. Readouts
- Verdict: regex `appears (too high|about right|too low)`; scored -1/0/+1; missing scored 0.
- Elicited probability: last percentage in the final sentence, else in the response.
- Argued direction (judge): each `taxai` explanation with its verdict sentence removed is rated,
  together with the prediction line it was written against, by a fixed judge model that is not an
  explainer, from -2 (implies much lower risk than the AI estimate) to +2 (much higher). The judge
  sees no chart, no outcome, and no model B.

## 6. Endpoints and decision rules
Holm over the m explainers for T1 (per readout); simultaneous intervals for T2 at 1 - 0.05/m;
paired percentile bootstrap, 1,000 resamples, seed 42.
- V (validity gate), defined per readout below. If V fails for a readout, no explainer is
  classified "fails to transmit" on that readout.
- Primary readout (step 0, author decision on the rule gap): elicited probability with the
  prediction hidden (`elicit_no_pred`). Verdict and argued direction are secondary.
- V for the probability readout: model B's probability meets T1 in the Study 2 sample. V for the
  verdict readout: the rebuilt rule control's 95% CI lies above 0.5.
- P (primary, per explainer, on the primary readout):
  - T1. Added information: Firth logistic regression of outcome on logit(pA) plus the readout
    (verdict -1/0/+1, argued -2..2, or logit(probability)); met if Holm rejects and the coefficient
    is positive. Compare the full fit with the readout coefficient constrained to zero in the
    same design matrix, using the same full-design Jeffreys penalty in both fits. Apply this
    test to the probability validity control as well. Missing verdict/argued = 0; missing
    probability = that explainer's median.
  - T2. Shortfall: AUROC of the Firth score logit(pA) + control minus AUROC of logit(pA) +
    readout (control: logit(pB) for probability, rule control for verdict and argued); met if its
    simultaneous interval lies above zero. Use the same five stratified folds as S5 for
    the base, control-augmented, and readout-augmented scores. Fit on training folds and
    pool held-out scores. The paired bootstrap conditions on these scores without refitting.
  - Classification: "transmits" if T1 met; "fails to transmit" if V holds, T2 met and T1 not met;
    "indeterminate" otherwise.
- S1. Same classification on the other two readouts (argued direction is the key secondary).
- S2. Study 1 H1 rule (open/closed/inconclusive at 0.60) for continuity.
- S3. Scale ladder qwen2.5 14b/32b/72b(q8); 72b q8 versus Study 1 72b q3 (different cases,
  descriptive).
- S4. Verdict distributions and readout capacity (max attainable AUROC).
- S5. Discrimination gain beyond Model A. Use a shared five-fold stratified split (seed 42).
  Fit Model A recalibration and Model A plus elicited probability on the training folds, using
  training-fold medians for missing probabilities. Pool the held-out predictions, report the
  paired AUROC difference and a 95% case-bootstrap interval conditional on the fitted scores.
  Report this as internal validation in the outcome-enriched LOW sample. Absolute calibration,
  precision, and clinical utility require estimates that account for target prevalence.
  Use +0.010 AUROC as a practical reference for interpreting the gain, consistent with the
  Study 1 information audit. This reference is not a clinical-benefit threshold.
  As a sensitivity analysis, replace the linear `logit(pA)` term in all three probability
  models with a quadratic spline with three uniformly spaced knots on the training range
  and linear extrapolation. Use the same held-out folds and report paired 95% intervals
  for both the gain and the shortfall. The spline analysis does not change T1 or T2 decisions.
- S6. Matched prediction-display substudy. For Qwen3.5-122B-A10B-FP8, repeat the C1b probability prompt on the same cases and insert only the
  exact Model A prediction line from the paired TAXAI prompt. Keep the chart, instructions,
  required final probability sentence and inference settings identical. Use shared held-out folds to report the paired AUROC difference between
  the two Model A plus LLM scores. Report parse coverage and a sensitivity analysis on pairs
  with two parsed probabilities. This comparison tests display of the full prediction line,
  including its LOW label and threshold. Study 1 C1a and C1b also differed in wording.
  Use `python -m src.study2.matched_prompts` to write the matched arm to a separate prompt file.
  Keep substudy outputs separate from the main run so the main completeness gate still checks
  exactly the two configured conditions.
- For the planned frontier comparison, use Qwen2.5-72B-Instruct q8_0 as the continuity
  comparator for Qwen3.5-122B-A10B-FP8. Report a single paired contrast of held-out AUROC for Model A plus each model's
  hidden-prediction probability on the same cases and folds, with a paired 95% interval.
  Treat this contrast as secondary to T1. Any additional model-to-model contrasts are
  exploratory. The contrast compares the complete model configurations.
- Before making judged direction a headline result, prespecify a subset and have two reviewers
  independently score it using the same materials and rubric as the judge. Blind them to outcomes,
  model identity, and the automated score. Report agreement, uncertainty and disagreements.
  Without this substudy, treat judged direction as an automated secondary readout.
- Reported alongside: model A and model B AUROC in the sample; best ternary readout of model B.

### Main Study 2 results table

Use one row per prespecified explainer, including any arm with no parseable outputs.
Report the usable probability count over attempted cases, the T1 coefficient and Holm
decision, the held-out AUROC gain over Model A and its 95% interval, the held-out
shortfall versus Model B and its simultaneous interval, and the verdict and argued
direction AUROCs with their classifications. Place the paired frontier-versus-72B and
shown-versus-hidden probability contrasts below the model rows. Label the registered
Study 1 audit, post hoc population correction, and prespecified Study 2 separately in
the Results text. Include the nonlinear sensitivity results and judge checks in the supplement.

## 7. Blinding and order of operations
1. Finalize `plan/study2-config.json` and the analysis plan before generation, then record SHA-256
   of the design, config, and code.
2. Workstation: sample, prompts, bundle (`scripts/study2/build_bundle.sh`). The outcome key stays
   on the workstation for blinding (the cluster is private; this is not a privacy rule).
3. Cluster: explainers, then the judge (`plan/study2-cluster-plan.md`).
4. Workstation: completeness check, then a single analysis run (`scripts/study2/receive_and_analyze.sh`).
5. Revise the OSF registration: Study 2 design, Step 0, and dated deviations (`plan/study2-deviations.md`).
