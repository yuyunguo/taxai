"""Added descriptive quantity (deviation log 2026-12-05): held-out AUROC gain of Model B over Model A.

Uses the same five stratified folds, Firth fits, and bootstrap as the S5/T2 analysis
(analyze._held_out_scores). The Model A and Model A + pB scores do not depend on the readout;
this is checked by computing them with two different explainers. Aggregate output only.

Usage:
    python -m src.study2.analyzer_gain --config plan/study2-config.json \
        --key data_v2/study2/cases_key.parquet --runs data_v2/study2/runs --out data_v2/study2/analyzer_gain.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .analyze import _held_out_scores, control_scores
from .config import load_config
from .score import readouts
from .stats import paired_auroc_diff

logger = logging.getLogger(__name__)


def analyzer_gain(cfg, key: pd.DataFrame, reads: pd.DataFrame) -> Dict[str, object]:
    """Held-out gain of Model A + pB over Model A (linear and spline), with a readout-independence check."""
    key = key.sort_values("case_id").reset_index(drop=True)
    y, p_a = key["y"].values.astype(float), key["pA"].values
    ctrl = control_scores(key)["pB"]
    out: Dict[str, object] = {"n_cases": int(len(key)), "events": int(y.sum())}
    tags = [e.tag for e in cfg.explainers][:2]
    for nonlinear in (False, True):
        runs = []
        for tag in tags:
            vals = key[["case_id"]].merge(reads[reads["explainer"] == tag], on="case_id", how="left")["probability"]
            base, _, control = _held_out_scores(y, p_a, "probability", vals, ctrl, cfg.boot_seed, nonlinear=nonlinear)
            runs.append((base, control))
        same = bool(np.allclose(runs[0][0], runs[1][0]) and np.allclose(runs[0][1], runs[1][1]))
        if not same:
            raise RuntimeError("Model A / Model A + pB held-out scores depend on the readout")
        base, control = runs[0]
        out["spline" if nonlinear else "linear"] = {
            "heldout_auroc_model_A": round(float(roc_auc_score(y, base)), 4),
            "heldout_auroc_model_A_plus_B": round(float(roc_auc_score(y, control)), 4),
            "heldout_auprc_model_A": round(float(average_precision_score(y, base)), 4),
            "heldout_auprc_model_A_plus_B": round(float(average_precision_score(y, control)), 4),
            "gain_B_over_A": paired_auroc_diff(y, control, base, cfg.n_boot, cfg.boot_seed),
            "readout_independent": same}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--config", "--key", "--runs", "--out"):
        ap.add_argument(a, type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = analyzer_gain(cfg, pd.read_parquet(args.key), readouts(args.runs))
    args.out.write_text(json.dumps(res, indent=2, default=float))
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
