"""Study 2 analysis (design section 6): validity gates, added information, shortfall, classification.

Joins readouts with the outcome key and writes one aggregate JSON (no case-level rows).

Usage (workstation, after the cluster run is copied back):
    python -m src.study2.analyze --config plan/study2-config.json --key data_v2/study2/cases_key.parquet \
        --prompts data_v2/study2/prompts.jsonl --runs data_v2/study2/runs --out data_v2/study2/study2_results.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

from .config import Study2Config, load_config
from .runner import model_tag, read_jsonl
from .score import parse_probability, readouts
from .validate import validate_matched_run, validate_run
from .stats import added_information, auroc_ci, firth, holm, logit, paired_auroc_diff, wald_ci

logger = logging.getLogger(__name__)
READOUT_CONTROL = {"probability": "pB", "verdict": "rule", "argued": "rule"}


def _covariate(name: str, v: pd.Series, median: float | None = None) -> np.ndarray:
    """Numeric covariate for a readout; missing verdict/argued -> 0 (neutral), missing probability ->
    the explainer's median probability (so missingness cannot carry information)."""
    if name == "probability":
        if median is None:
            median = v.median() if v.notna().any() else 0.5
        return logit(v.fillna(median).values)
    return v.fillna(0).astype(float).values


def control_scores(key: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Validity controls on each readout's scale."""
    return {"pB": logit(key["pB"].values), "rule": key["rule_score"].astype(float).values}


def _held_out_scores(y: np.ndarray, p_a: np.ndarray, name: str, values: pd.Series,
                     control: np.ndarray, seed: int, *, nonlinear: bool = False) -> np.ndarray:
    """Return held-out scores for Model A alone, Model A + readout, and Model A + control."""
    logits = logit(p_a).reshape(-1, 1)
    scores = np.empty((3, len(y)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in folds.split(logits, y):
        features = logits
        if nonlinear:
            spline = SplineTransformer(n_knots=3, degree=2, include_bias=False,
                                       extrapolation="linear")
            features = spline.fit(logits[train]).transform(logits)
        base = np.column_stack([np.ones(len(y)), features])
        scores[0, test] = base[test] @ firth(base[train], y[train])["beta"]

        median = None
        if name == "probability":
            observed = values.iloc[train].dropna()
            median = float(observed.median()) if len(observed) else 0.5
        x = _covariate(name, values, median)
        for i, additional in enumerate((x, control), start=1):
            design = np.column_stack([base, additional])
            if np.linalg.matrix_rank(design[train]) == design.shape[1]:
                scores[i, test] = design[test] @ firth(design[train], y[train])["beta"]
            else:
                scores[i, test] = scores[0, test]
    return scores


def evaluate_readout(y: np.ndarray, p_a: np.ndarray, name: str, values: pd.Series,
                     ctrl: np.ndarray, cfg: Study2Config) -> Dict[str, object]:
    """Report added information and compare held-out discrimination on matched cases."""
    x = _covariate(name, values)
    ai = added_information(y, p_a, x)
    seed = cfg.boot_seed
    base, augmented, control = _held_out_scores(y, p_a, name, values, ctrl, seed)
    level = 1 - cfg.alpha_per_explainer
    t2 = paired_auroc_diff(y, control, augmented, cfg.n_boot, seed, level)
    result = {"auroc": auroc_ci(y, x, cfg.n_boot, seed), "coef": round(ai["coef"], 4),
              "coef_ci95": wald_ci(ai["coef"], ai["se"]) if np.isfinite(ai["se"]) else None,
              "lr": round(ai["lr"], 3), "p": ai["p"], "shortfall_vs_control": t2,
              "max_auroc_if_constant": 0.5 if np.allclose(x, x[0]) else None}
    if name == "probability":
        result["oof_auroc_gain_over_model_A"] = paired_auroc_diff(y, augmented, base, cfg.n_boot, seed)
        base, augmented, control = _held_out_scores(y, p_a, name, values, ctrl, seed, nonlinear=True)
        result["oof_nonlinear_model_A"] = {
            "gain_over_model_A": paired_auroc_diff(y, augmented, base, cfg.n_boot, seed),
            "shortfall_vs_control": paired_auroc_diff(y, control, augmented, cfg.n_boot, seed),
        }
    return result


def classify(t1: bool, t2: bool, valid: bool) -> str:
    """Design section 6 classification."""
    if t1:
        return "transmits"
    if valid and t2:
        return "fails to transmit"
    return "indeterminate"


def analyze(cfg: Study2Config, key: pd.DataFrame, reads: pd.DataFrame,
            matched: pd.Series | None = None) -> Dict[str, object]:
    """Full analysis; key columns case_id, y, pA, pB, rule_score."""
    key = key.sort_values("case_id").reset_index(drop=True)
    y, p_a = key["y"].values.astype(float), key["pA"].values
    ctrls = control_scores(key)
    out: Dict[str, object] = {
        "n_cases": int(len(key)), "events": int(y.sum()),
        "model_A": auroc_ci(y, p_a, cfg.n_boot, cfg.boot_seed),
        "model_B": auroc_ci(y, key["pB"].values, cfg.n_boot, cfg.boot_seed),
        "validity": {}, "explainers": {}}
    for name, c in (("probability", "pB"), ("verdict", "rule"), ("argued", "rule")):
        ai = added_information(y, p_a, ctrls[c])
        out["validity"][name] = {"control": c, "auroc": auroc_ci(y, ctrls[c], cfg.n_boot, cfg.boot_seed),
                                 "added_info_p": ai["p"], "coef": round(ai["coef"], 4)}
    v = out["validity"]
    v["probability"]["valid"] = bool(v["probability"]["added_info_p"] < cfg.alpha and v["probability"]["coef"] > 0)
    for name in ("verdict", "argued"):
        v[name]["valid"] = bool(v[name]["auroc"]["ci"][0] > 0.5)

    per = {}
    probabilities = {}
    for e in cfg.explainers:
        r = key[["case_id"]].merge(reads[reads["explainer"] == e.tag], on="case_id", how="left")
        per[e.tag] = {}
        for name in ("probability", "verdict", "argued"):
            col = r[name]
            if col.notna().sum() == 0:
                continue
            res = evaluate_readout(y, p_a, name, col, ctrls[READOUT_CONTROL[name]], cfg)
            res["n_missing"] = int(col.isna().sum())
            if name == "probability":
                probabilities[e.tag] = col
            if name in ("verdict", "argued"):
                res["distribution"] = {str(int(k)): int(n) for k, n in col.dropna().value_counts().sort_index().items()}
            per[e.tag][name] = res
    # Holm across explainers, separately per readout; then classify.
    for name in ("probability", "verdict", "argued"):
        tags = [t for t in per if name in per[t]]
        rej = holm([per[t][name]["p"] for t in tags], cfg.alpha)
        for t, r in zip(tags, rej):
            res = per[t][name]
            res["t1_added_information"] = bool(r and res["coef"] > 0)
            res["t2_shortfall"] = bool(res["shortfall_vs_control"]["ci"][0] > 0)
            res["class"] = classify(res["t1_added_information"], res["t2_shortfall"], v[name]["valid"])
            res["study1_h1"] = ("open" if res["auroc"]["ci"][0] >= 0.60 else
                                "closed" if res["auroc"]["ci"][1] < 0.60 else "inconclusive")
    if cfg.frontier_model:
        frontier = cfg.frontier_model
        comparator = cfg.frontier_comparator
        contrasts = {}
        if frontier in probabilities:
            hidden = probabilities[frontier]
            hidden_scores = _held_out_scores(y, p_a, "probability", hidden, ctrls["pB"], cfg.boot_seed)[1]
            if comparator in probabilities:
                lower_scores = _held_out_scores(y, p_a, "probability", probabilities[comparator],
                                                ctrls["pB"], cfg.boot_seed)[1]
                contrasts["frontier_minus_comparator"] = paired_auroc_diff(
                    y, hidden_scores, lower_scores, cfg.n_boot, cfg.boot_seed)
            if matched is not None:
                shown = key["case_id"].map(matched)
                contrasts["matched_probability_parsed"] = int(shown.notna().sum())
                if shown.notna().any():
                    shown_scores = _held_out_scores(y, p_a, "probability", shown, ctrls["pB"], cfg.boot_seed)[1]
                    contrasts["shown_minus_hidden"] = paired_auroc_diff(
                        y, shown_scores, hidden_scores, cfg.n_boot, cfg.boot_seed)
                    complete = (shown.notna() & hidden.notna()).to_numpy()
                    contrasts["matched_complete_pairs"] = int(complete.sum())
                    if np.unique(y[complete]).size == 2:
                        contrasts["shown_minus_hidden_complete_pairs"] = paired_auroc_diff(
                            y[complete], shown_scores[complete], hidden_scores[complete],
                            cfg.n_boot, cfg.boot_seed)
        out["probability_contrasts"] = contrasts
    out["explainers"] = per
    out["primary_readout"] = cfg.primary_readout
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--matched-prompts", type=Path)
    ap.add_argument("--matched-runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    key = pd.read_parquet(args.key)
    if key["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs in outcome key")
    quality = validate_run(cfg, args.prompts, args.runs, set(key["case_id"]))
    matched = None
    if cfg.frontier_model:
        if args.matched_prompts is None or args.matched_runs is None:
            ap.error("the frontier configuration requires matched prompts and runs")
        quality["matched"] = validate_matched_run(cfg.frontier_model, args.matched_prompts,
                                                  args.matched_runs, set(key["case_id"]))
        path = args.matched_runs / "responses" / f"{model_tag(cfg.frontier_model)}.jsonl"
        matched = pd.Series({r["case_id"]: parse_probability(r["response"]) for r in read_jsonl(path)},
                            dtype=float)
    res = analyze(cfg, key, readouts(args.runs), matched)
    res["run_quality"] = quality
    args.out.write_text(json.dumps(res, indent=2, default=float))
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
