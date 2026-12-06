# Study 2 deviations

## 2026-12-04 — Design memo checksum

The author clarified that Study 2 has no frozen protocol. The design is being
revised for feasibility after co-author review. The earlier checksum manifest
records `ea766527c6a47440caec76f21c5c05ee40e1c1a7d397abb294bc408ad0df34fe`.
The memo reviewed during cluster setup had SHA-256
`7922e38b634922d029296a60dd501dcae848fea989754599def7b0be36fafd07`.
After this status correction, the working memo has SHA-256
`e87a17f3bb7f36c22f6a6edca0a6fa5887ea2347335adb8e79e687fc8677c48a`.
The config and listed source files matched the earlier manifest, which is
retained for provenance.

## 2026-12-04 — Ollama download

The runbook's unversioned Linux archive URL returned HTTP 404. Cluster setup
instead uses the official Ollama v0.40.21 Linux AMD64 release archive.

## 2026-12-04 — Pre-run statistical revision

The added-information test now constrains the readout coefficient within the
full design when fitting the null. Both likelihoods use the same Jeffreys
penalty. A synthetic regression check verifies invariance to changes in the
readout's units and origin. The analysis now also reports paired, five-fold
held-out AUROC gain over Model A for the probability readout.

A workstation check using patient IDs found zero overlap between 516 Study 1
patients and 776 Study 2 patients, with no repeated Study 2 patients. Only
aggregate counts were exported. The design now records the evidence needed for
a direct frontier-model comparison and for a headline claim based on the
automated judge.

## 2026-12-04 — Production validation and matched prompt plan

The analysis entry point now rejects incomplete or mismatched explainer and
judge outputs. It checks the expected keys and prompt hashes before joining
outcomes. Aggregate output includes the counts of empty, truncated, unparsed,
and provider-flagged refusal responses. Free-text refusals without a provider
flag remain in the unparsed count.

The working design adds a matched prediction-display substudy, a practical
reference for AUROC gain, and blinded human scoring procedures. The frontier
checkpoint for the matched arm is pending the cluster feasibility test.

## 2026-12-04 — Held-out benchmark and baseline sensitivity

T2 now compares Model A plus control and Model A plus readout using the same
five held-out folds as the discrimination gain. The probability analysis also
compares the gain and shortfall after allowing a quadratic spline for Model A's
logit. Spline knots and probability imputation use training-fold data. No
outcomes were combined with Study 2 explainer responses during this revision.

## 2026-12-04 — Frontier production configuration

Slurm job 45547 completed on four H100s using vLLM 0.17.1 and Qwen3.5-122B-A10B-FP8.
All 20 synthetic outputs parsed and none were truncated. Median latency was
10.47 seconds per prompt. The working production configuration pins this
checkpoint, adds it as the seventh main explainer, and includes its separate
matched prediction-display arm. The main prompt file retains its original hash.

The revised runner smoke test is Slurm job 45548. The container image
SHA-256 is `63e1b6d9de35cad2a35ad275329aae3a04d81c3ee4fcbf4d49bd14186aca1203`.
The workstation generated 776 separate matched prompts. The cluster verified
SHA-256 `f5d646d409d68ed3c31a7f05239c9a1b6c8a06de0285696dee95766b1b796c91`
for those prompts and verified the original main prompt hash.

### Production submission

The study team recorded the revised production protocol and implementation in
`study2-production.sha256` before submitting any patient jobs. The workstation
and the cluster both verified that manifest. Frontier production job 45550 was
submitted with an after-success dependency on synthetic runner job 45548.
The remaining Ollama jobs are staged separately so the frontier arm can run
while their checkpoints download. No third-party API is used.

### Ollama submissions

Both large-checkpoint synthetic preflights completed successfully and loaded
fully on their assigned GPUs. Qwen2.5-72B (45555) and GPT-OSS 120B (45556)
each returned two parseable verdicts and two parseable probabilities with
zero truncations. The full Ollama digest list was present before submission.

The six Ollama production jobs were submitted as 45576 through 45581 in
configuration order. Judge job 45582 depends on successful completion of
those six jobs and frontier job 45550.

## 2026-12-05 — Added descriptive quantity: analyzer channel gain

After the single analysis run (12:52 ET), `src/study2/analyzer_gain.py` computed the held-out AUROC
gain of Model A + pB over Model A using the same folds, fits, and bootstrap as S5/T2. The result was
+0.0154 [0.0007, 0.0303]; with the spline, +0.0152 [-0.0005, 0.0307]. The scores were checked for
independence from the readout. The quantity is descriptive and changes no T1, T2, or V decision.
Output: `data_v2/study2/analyzer_gain.json` (aggregate).

## 2026-12-05 — Clinician check of the judge agent

The author and the PI approved a two-clinician check of the argued-direction judge
(`plan/manuscript-revision-plan-v5.md` on the Mac, section 3). The subset, materials, and
analysis rule are recorded below when drawn.

Subset drawn 2026-12-05 13:10 ET with `python -m src.study2.clinician_check draw`. It has 140
explanations (20 per explainer, seed 2027) and was drawn before any clinician scoring. The
rater_A.csv and rater_B.csv sheets are identical, SHA-256
4104b2cf095b9000a14ed41d730a43b966db40aab57328701f2cf995126237e4. key_private.csv (stays on the
workstation) has SHA-256 e3a8bab9bc9043fef304f8bd527475318b55842e0bb4158d7fa390ef5f62ed57, and
instructions.md has SHA-256 dcccf21bede3d385b671c36283b77d7c341027e6b3eb974175c585db4f1f1978.
Primary statistic: quadratic-weighted kappa between the judge and the mean clinician rating (halves
rounded away from zero), with a 2,000-resample item-bootstrap 95% CI. The judge counts as validated
for direction if the lower bound is >= 0.40 and the kappa is >= the clinician-clinician kappa - 0.15.

## 2026-12-05 — Clinician check made lighter before any scoring

At 16:40 ET, before any rater sheet was distributed or scored, the clinician check was reduced
to fit the raters' time (about 30 minutes each instead of 2-3 hours).
`src/study2/clinician_check_light.py` (SHA-256
e280620cbba807c2b79552a1fbe5f416344b3e4024a36812f273d3e5c45f1e55) replaces the 140-item protocol.

- Items: 42, nested in the hashed 140-item draw. The rule takes the first six items of each
  explainer in sheet order and uses the explainer label only, never the judge score.
- Scale: three choices (Lower / Consistent / Higher), the direction the manuscript claims. The
  judge's -2..+2 score is reduced to its sign before comparison.
- Sheets: one-tab Excel workbooks with a dropdown per item, identical for raters A and B. SHA-256:
  items_light.csv abcd47c92b4def6ada894068065f387dcf1aa2dc33be665f75d6c2dfe6985934;
  key_light_private.csv 48f6b27fc79298a85947bf4597ed42b2a070d5539c1fa6e9f6da304ff0dc1b99
  (stays on the workstation); rating_sheet_A.xlsx
  e9021d7960d0226a4eb14e9a720d7662f89f8f8ffa0a840541469d6e98c71b76; rating_sheet_B.xlsx
  1bc2079ddaaef7f6fb1dd4438da87e606970f1c0b629e56a24739169aa6298d6.
- Primary statistic: Gwet's AC1 between the judge's direction and each clinician, averaged over
  the two clinicians, with a 2,000-resample item-bootstrap 95% CI (seed 42). AC1 replaces
  weighted kappa because the judge's scores are concentrated in one category.
- Rule: the judge counts as validated for direction if the lower CI limit of the primary AC1 is
  >= 0.40 and the primary AC1 is no more than 0.15 below the clinician-clinician AC1. The claim
  that most explanations argue for higher risk is supported if the lower CI limit of the pooled
  clinician share of "Higher" exceeds 0.50.
- Also reported: raw agreement (judge vs each clinician; clinician vs clinician), the judge
  share of "Higher", confusion tables, and items on which the judge and a clinician chose
  opposite directions.

## 2026-12-05 — Optional third clinician rater, rule fixed before any scoring (17:05 ET)

- **Change:** a third workbook, rating_sheet_C.xlsx, was generated from the hashed items_light.csv (the same 42 items and order as A and B). It will be used only if a third clinician (a fellow) is available. Sheets A and B and the item file are unchanged (hashes as recorded above).
- **Rule if three sheets are returned:**
  - primary statistic = mean judge-vs-clinician AC1 over all three clinicians;
  - clinician reference = mean pairwise clinician AC1;
  - share "higher" pooled over all three;
  - thresholds unchanged (lower CI ≥ 0.40; within 0.15 of the clinician reference; majority-higher if lower CI > 0.50).
- **Two sheets:** the result is identical to the original two-rater rule.
- **Partial returns:** a third sheet is analyzed only if it is returned complete; it is never dropped after its ratings are seen.
- **Timing:** no sheet had been returned or scored when this rule was fixed.
- **Hashes (SHA-256):**
  - rating_sheet_C.xlsx: de531bc250261f2fadae32aef1847fe7df0fb5842ba0e32584a8a66c1998cb70
  - src/study2/clinician_check_light.py: 9c754d3d6fe3cbcee59db6eb140c2a809e5ae41be35e28eab75da40dbc559274

## 2026-12-05 — Four clinician raters planned (C.R.M. plus three clinical fellows), fixed before any scoring (23:03 ET)

- **Change:** the corresponding author agreed that three clinical fellows rate in addition to C.R.M., so four sheets (A–D) are planned. A fourth workbook, rating_sheet_D.xlsx, was generated from the hashed items_light.csv (the same 42 items in the same order). Sheets A, B, and C and the item file are unchanged (hashes as recorded above). The scoring code gained an optional `--rater-d`; the analysis is unchanged.
- **Rule:** the averaging rule fixed at 17:05 ET applies to any number of complete sheets:
  - primary statistic = mean judge-vs-clinician AC1 over all clinicians who return a complete sheet;
  - clinician reference = mean pairwise clinician AC1;
  - share "higher" pooled over all of them;
  - thresholds unchanged (lower CI ≥ 0.40; within 0.15 of the clinician reference; majority-higher if lower CI > 0.50).
- **Partial returns:** a sheet is analyzed only if it is returned complete; no complete sheet is dropped after its ratings are seen. If fewer than four are returned, the manuscript reports the number used.
- **Timing:** no sheet had been returned or scored when this rule was fixed (no agreement output exists).
- **Hashes (SHA-256):**
  - rating_sheet_D.xlsx: e4034632b80bee27bca24ebbc5fef2abe71a094bb2b6393a0067b5b5ea982811
  - src/study2/clinician_check_light.py: bd9cde0a4f0149d86ab63aa79ad0a6fba50bb7433075d090c358d1ba4351fd3e
