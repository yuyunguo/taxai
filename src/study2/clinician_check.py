"""Clinician check of the argued-direction judge agent (revision plan v5, section 3).

Three steps, all on the workstation (explanations quote chart values, so the materials are MIMIC data):
    draw      choose the subset (20 explanations per explainer, seed 2027) and write rater sheets
    score     join two completed rater sheets with the judge scores and write aggregate agreement JSON

Raters see exactly what the judge saw: the prediction line and the explanation with its verdict
sentence removed. They do not see the chart, the outcome, the model identity, Model B, or the
judge score.

Usage:
    python -m src.study2.clinician_check draw --runs data_v2/study2/runs \
        --prompts data_v2/study2/prompts.jsonl --out data_v2/study2/clinician_check
    python -m src.study2.clinician_check score --dir data_v2/study2/clinician_check \
        --rater-a rater_A_completed.csv --rater-b rater_B_completed.csv --out clinician_check_results.json
"""

import argparse
import csv
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .judge import JUDGE_PROMPT, prediction_line, strip_verdict
from .runner import read_jsonl

logger = logging.getLogger(__name__)
SCALE = (-2, -1, 0, 1, 2)
SUBSET_SEED = 2027
PER_MODEL = 20
KAPPA_FLOOR = 0.40
KAPPA_MARGIN = 0.15
SHEET_FIELDS = ["item_id", "ai_prediction", "explanation", "score"]


def draw_subset(judge_rows: Sequence[Dict], per_model: int = PER_MODEL,
                seed: int = SUBSET_SEED) -> List[Dict]:
    """Stratified random subset: per_model judged explanations per explainer, in shuffled order.

    Returns dicts with item_id, model, case_id, judge_score.

    Raises:
        ValueError: if an explainer has fewer than per_model judged explanations.
    """
    rng = random.Random(seed)
    by_model: Dict[str, List[Dict]] = {}
    for r in judge_rows:
        by_model.setdefault(r["model"], []).append(r)
    picked = []
    for model in sorted(by_model):
        rows = sorted(by_model[model], key=lambda r: r["case_id"])
        if len(rows) < per_model:
            raise ValueError(f"{model}: only {len(rows)} judged explanations")
        picked += rng.sample(rows, per_model)
    rng.shuffle(picked)
    return [{"item_id": f"C-{i + 1:03d}", "model": r["model"], "case_id": r["case_id"],
             "judge_score": r["score"]} for i, r in enumerate(picked)]


def rater_items(subset: Sequence[Dict], prompts: Dict[str, str],
                responses: Dict[Tuple[str, str], str]) -> List[Dict]:
    """Materials per item, identical to the judge's input (prediction line + verdict-stripped text)."""
    return [{"item_id": s["item_id"],
             "ai_prediction": prediction_line(prompts[s["case_id"]]),
             "explanation": strip_verdict(responses[(s["model"], s["case_id"])]) or "(empty)",
             "score": ""} for s in subset]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_materials(subset: Sequence[Dict], items: Sequence[Dict], out: Path) -> Dict[str, str]:
    """Write rater sheets (A and B, same content), instructions, and the private key; return hashes."""
    out.mkdir(parents=True, exist_ok=True)
    for rater in ("A", "B"):
        with open(out / f"rater_{rater}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            w.writeheader()
            w.writerows(items)
    with open(out / "key_private.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "model", "case_id", "judge_score"])
        w.writeheader()
        w.writerows(subset)
    (out / "instructions.md").write_text(INSTRUCTIONS)
    names = ["rater_A.csv", "rater_B.csv", "key_private.csv", "instructions.md"]
    hashes = {n: _sha256(out / n) for n in names}
    (out / "manifest.json").write_text(json.dumps(
        {"seed": SUBSET_SEED, "per_model": PER_MODEL, "n_items": len(subset), "sha256": hashes}, indent=2))
    return hashes


def round_half_away(v: float) -> int:
    """Round to the nearest integer, halves away from zero (mean of two integer ratings)."""
    return int(np.sign(v) * np.floor(abs(v) + 0.5))


def quadratic_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Quadratic-weighted Cohen's kappa on the -2..+2 scale; NaN if expected disagreement is zero."""
    k = len(SCALE)
    idx = {v: i for i, v in enumerate(SCALE)}
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[int(x)], idx[int(y)]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float)
    den = (w * exp).sum()
    return float("nan") if den == 0 else float(1 - (w * obs).sum() / den)


def kappa_ci(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> Dict[str, object]:
    """Point estimate and 95% item-bootstrap percentile interval for quadratic kappa."""
    rng = np.random.default_rng(seed)
    n = len(a)
    boots = [quadratic_kappa(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    boots = np.array([x for x in boots if np.isfinite(x)])
    ci = np.percentile(boots, [2.5, 97.5]).round(3).tolist() if len(boots) else [None, None]
    return {"kappa": round(quadratic_kappa(a, b), 3), "ci": ci}


def read_sheet(path: Path) -> Dict[str, int]:
    """Completed rater sheet -> {item_id: score}.

    Raises:
        ValueError: on a missing or out-of-scale score.
    """
    scores = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            raw = (row.get("score") or "").strip().replace("+", "")
            try:
                s = int(float(raw))
            except ValueError as e:
                raise ValueError(f"{path.name} {row['item_id']}: score {raw!r} is not a number") from e
            if s not in SCALE:
                raise ValueError(f"{path.name} {row['item_id']}: score {s} outside -2..+2")
            scores[row["item_id"]] = s
    return scores


def agreement(judge: Dict[str, int], rater_a: Dict[str, int], rater_b: Dict[str, int],
              n_boot: int = 2000, seed: int = 42) -> Dict[str, object]:
    """Prespecified agreement analysis; aggregate output only (item IDs, no case IDs).

    Raises:
        ValueError: if the three score sets do not cover the same items.
    """
    if not (set(judge) == set(rater_a) == set(rater_b)):
        raise ValueError("judge and rater sheets cover different items")
    ids = sorted(judge)
    j = np.array([judge[i] for i in ids])
    a = np.array([rater_a[i] for i in ids])
    b = np.array([rater_b[i] for i in ids])
    m = np.array([round_half_away((x + y) / 2) for x, y in zip(a, b)])
    primary = kappa_ci(j, m, n_boot, seed)
    clin = kappa_ci(a, b, n_boot, seed)
    sign = lambda v: np.sign(v)  # noqa: E731  (-1, 0, +1)
    confusion = {str(js): {str(ms): int(((j == js) & (m == ms)).sum()) for ms in SCALE} for js in SCALE}
    big = [ids[k] for k in range(len(ids)) if max(abs(j[k] - a[k]), abs(j[k] - b[k])) >= 2]
    validated = bool(primary["ci"][0] is not None and primary["ci"][0] >= KAPPA_FLOOR
                     and primary["kappa"] >= clin["kappa"] - KAPPA_MARGIN)
    return {"n_items": len(ids),
            "primary_judge_vs_mean_clinician": primary,
            "clinician_vs_clinician": clin,
            "judge_vs_rater_A": kappa_ci(j, a, n_boot, seed),
            "judge_vs_rater_B": kappa_ci(j, b, n_boot, seed),
            "direction_agreement_judge_vs_mean": round(float((sign(j) == sign(m)).mean()), 3),
            "direction_agreement_clinicians": round(float((sign(a) == sign(b)).mean()), 3),
            "exact_agreement_judge_vs_mean": round(float((j == m).mean()), 3),
            "confusion_judge_rows_mean_clinician_cols": confusion,
            "items_disagreeing_by_2_or_more": big,
            "rule": f"validated if lower CI of primary kappa >= {KAPPA_FLOOR} and primary kappa >= "
                    f"clinician kappa - {KAPPA_MARGIN}",
            "validated_for_direction": validated}


INSTRUCTIONS = f"""# Scoring instructions: argued direction of AI explanations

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
"""
assert "Taken as a whole" in JUDGE_PROMPT  # rubric above must match the judge prompt


def _draw(args: argparse.Namespace) -> None:
    judge_rows = read_jsonl(args.runs / "judge" / "argued_direction.jsonl")
    subset = draw_subset(judge_rows)
    prompts = {r["case_id"]: r["prompt"] for r in read_jsonl(args.prompts) if r["condition"] == "taxai"}
    responses = {}
    for src in (args.runs / "responses").glob("*.jsonl"):
        for r in read_jsonl(src):
            if r["condition"] == "taxai":
                responses[(r["model"], r["case_id"])] = r["response"]
    hashes = write_materials(subset, rater_items(subset, prompts, responses), args.out)
    logger.info(f"wrote {len(subset)} items to {args.out}; sha256 {json.dumps(hashes)}")


def _score(args: argparse.Namespace) -> None:
    with open(args.dir / "key_private.csv", newline="") as f:
        judge = {r["item_id"]: int(r["judge_score"]) for r in csv.DictReader(f)}
    res = agreement(judge, read_sheet(args.rater_a), read_sheet(args.rater_b))
    args.out.write_text(json.dumps(res, indent=2))
    logger.info(f"wrote {args.out}; validated_for_direction={res['validated_for_direction']}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--runs", type=Path, required=True)
    d.add_argument("--prompts", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--rater-a", type=Path, required=True)
    s.add_argument("--rater-b", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    _draw(args) if args.cmd == "draw" else _score(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
