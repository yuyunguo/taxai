"""Post hoc calendar-period sensitivity for Study 2 (plan/posthoc-study2-period.md, hashed 2026-12-06).

Workstation only. Reads the outcome key, readouts and cohort periods; writes aggregate JSON only.
P1: production analyze() on 2008-2016 patients. P2: period-adjusted Firth T1 on all patients.
P3: era detectability of each readout among non-events.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .analyze import READOUT_CONTROL, _covariate, analyze, control_scores
from .config import Study2Config, load_config
from .runner import model_tag, read_jsonl
from .score import parse_probability, readouts
from .stats import auroc_ci, firth, holm, logit

logger = logging.getLogger(__name__)
EARLY = ("2008 - 2010", "2011 - 2013", "2014 - 2016")
REFERENCE_PERIOD = "2008 - 2010"


def period_dummies(period: pd.Series) -> np.ndarray:
    """Indicators for each period except the reference (2008-2010)."""
    levels = sorted(p for p in period.unique() if p != REFERENCE_PERIOD)
    return np.column_stack([(period == p).astype(float).values for p in levels])


def adjusted_t1(y: np.ndarray, p_a: np.ndarray, x: np.ndarray, dummies: np.ndarray) -> Dict[str, float]:
    """Production T1 (nested Firth LR, standardized readout, null within full design) plus period terms."""
    if np.ptp(x) == 0:
        return {"coef": 0.0, "lr": 0.0, "p": 1.0}
    centered = np.asarray(x, dtype=float) - np.mean(x)
    scale = np.std(centered)
    design = np.column_stack([np.ones(len(y)), logit(p_a), dummies, centered / scale])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return {"coef": 0.0, "lr": 0.0, "p": 1.0}
    full = firth(design, y)
    null = firth(design, y, fix_last=True)
    lr = max(0.0, 2 * (full["ll"] - null["ll"]))
    return {"coef": round(float(full["beta"][-1] / scale), 4), "lr": round(lr, 3), "p": float(chi2.sf(lr, 1))}


def _readout_columns(cfg: Study2Config, key: pd.DataFrame, reads: pd.DataFrame) -> Dict[str, Dict[str, pd.Series]]:
    out: Dict[str, Dict[str, pd.Series]] = {}
    for e in cfg.explainers:
        r = key[["case_id"]].merge(reads[reads["explainer"] == e.tag], on="case_id", how="left")
        out[e.tag] = {n: r[n] for n in ("probability", "verdict", "argued") if n in r and r[n].notna().any()}
    return out


def p2_adjusted(cfg: Study2Config, key: pd.DataFrame, reads: pd.DataFrame) -> Dict[str, object]:
    """Period-adjusted T1 on the full sample, Holm across explainers per readout."""
    y, p_a = key["y"].values.astype(float), key["pA"].values
    dummies = period_dummies(key["period"])
    ctrls = control_scores(key)
    res: Dict[str, object] = {"validity_pB": adjusted_t1(y, p_a, ctrls["pB"], dummies), "explainers": {}}
    cols = _readout_columns(cfg, key, reads)
    for name in ("probability", "verdict", "argued"):
        tags = [t for t in cols if name in cols[t]]
        tests = {t: adjusted_t1(y, p_a, _covariate(name, cols[t][name]), dummies) for t in tags}
        rejected = holm([tests[t]["p"] for t in tags], cfg.alpha)
        for t, r in zip(tags, rejected):
            tests[t]["holm_reject_and_positive"] = bool(r and tests[t]["coef"] > 0)
            res["explainers"].setdefault(t, {})[name] = tests[t]
    return res


def p3_era(cfg: Study2Config, key: pd.DataFrame, reads: pd.DataFrame) -> Dict[str, object]:
    """AUROC for 2017-2022 vs 2008-2016 among non-events (outcome removed)."""
    ne = key[key["y"] == 0].reset_index(drop=True)
    late = (~ne["period"].isin(EARLY)).astype(int).values
    res: Dict[str, object] = {"n_nonevents": int(len(ne)), "n_late": int(late.sum()),
                              "model_A": auroc_ci(late, logit(ne["pA"].values), cfg.n_boot, cfg.boot_seed),
                              "model_B": auroc_ci(late, logit(ne["pB"].values), cfg.n_boot, cfg.boot_seed),
                              "explainers": {}}
    cols = _readout_columns(cfg, ne, reads)
    for t, by_name in cols.items():
        res["explainers"][t] = {n: auroc_ci(late, _covariate(n, s), cfg.n_boot, cfg.boot_seed)
                                for n, s in by_name.items()}
    return res


def _classes(result: Dict[str, object]) -> Dict[str, Dict[str, str]]:
    return {t: {n: r["class"] for n, r in v.items()} for t, v in result["explainers"].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--matched-runs", type=Path, required=True)
    ap.add_argument("--full-results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cohort = pd.read_parquet(args.cohort, columns=["hadm_id", "anchor_year_group"]).drop_duplicates("hadm_id")
    key = pd.read_parquet(args.key).merge(cohort, on="hadm_id", how="left").rename(
        columns={"anchor_year_group": "period"})
    if key["period"].isna().any():
        raise ValueError("cases without a period")
    key = key.sort_values("case_id").reset_index(drop=True)
    reads = readouts(args.runs)
    path = args.matched_runs / "responses" / f"{model_tag(cfg.frontier_model)}.jsonl"
    matched = pd.Series({r["case_id"]: parse_probability(r["response"]) for r in read_jsonl(path)}, dtype=float)

    early = key[key["period"].isin(EARLY)].drop(columns=["hadm_id", "period"])
    p1 = analyze(cfg, early, reads, matched)
    full = json.loads(args.full_results.read_text())
    same = _classes(p1) == _classes(full)
    out = {"plan": "plan/posthoc-study2-period.md",
           "counts": {str(p): {"n": int(len(g)), "events": int(g["y"].sum())} for p, g in key.groupby("period")},
           "P1_restricted_2008_2016": p1, "P1_classifications_unchanged": bool(same),
           "P2_period_adjusted_T1": p2_adjusted(cfg, key, reads),
           "P3_era_detectability_nonevents": p3_era(cfg, key, reads)}
    text = json.dumps(out, indent=2, default=float)
    if "hadm_id" in text:
        raise RuntimeError("identifier leaked into aggregate output")
    args.out.write_text(text)
    logger.info(f"wrote {args.out}; P1 classifications unchanged: {same}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
