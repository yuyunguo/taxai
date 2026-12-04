"""Post hoc: cross-fitted Gate 1 for ventilation in a clinically refined in-ICU cohort.

Spec: plan/posthoc-crossfit-refined.md (hashed before computation). Folds are anchor-year groups;
five repeats; out-of-fold probabilities averaged over repeats. Writes aggregate results only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.posthoc_crossfit
"""

import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from .build import load_events
from .cohort_profile import SQL_CODE
from .config import DATA_DIR, DB, MODEL
from .gate1_outcomes import outcome_labels
from .gate2_v4 import OUT
from .info_ceiling import dynamics_features, paired_boot
from .posthoc_c133 import gate1_status, icu_exit_ids
from .posthoc_v4_gate1 import LIMITING

logger = logging.getLogger(__name__)
SEEDS = (0, 1, 2, 3, 4)
INTERMEDIATE = ("Neuro Intermediate", "Neuro Stepdown")


def fit_seeded(X: np.ndarray, y: np.ndarray, seed: int) -> XGBClassifier:
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    m = XGBClassifier(n_estimators=MODEL.n_estimators, max_depth=MODEL.max_depth,
                      learning_rate=MODEL.learning_rate, subsample=MODEL.subsample,
                      colsample_bytree=MODEL.colsample_bytree, eval_metric="logloss",
                      early_stopping_rounds=MODEL.early_stopping_rounds, random_state=seed,
                      n_jobs=-1, tree_method="hist")
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    return m


def crossfit(d: pd.DataFrame, cols: List[str], seed: int) -> np.ndarray:
    """Out-of-fold probabilities with anchor-year groups as folds."""
    p = np.zeros(len(d))
    X, y, g = d[cols].values.astype(np.float32), d["y"].values, d["anchor_year_group"].values
    for grp in np.unique(g):
        te = g == grp
        p[te] = fit_seeded(X[~te], y[~te], seed).predict_proba(X[te])[:, 1]
    return p


def estimate(d: pd.DataFrame, a: List[str], b: List[str]) -> Dict[str, object]:
    pa_runs, pb_runs = [], []
    for s in SEEDS:
        pa_runs.append(crossfit(d, a, s))
        pb_runs.append(crossfit(d, b, s))
        logger.info(f"seed {s} done (n={len(d)})")
    y, g = d["y"].values, d["anchor_year_group"].values
    pa, pb = np.mean(pa_runs, axis=0), np.mean(pb_runs, axis=0)
    au = paired_boot(y, pa, pb, roc_auc_score)
    per_repeat = [round(float(roc_auc_score(y, b_) - roc_auc_score(y, a_)), 4) for a_, b_ in zip(pa_runs, pb_runs)]
    per_fold = {str(k): {"n": int((g == k).sum()), "events": int(y[g == k].sum()),
                         "delta_auroc_mean_over_repeats": round(float(np.mean(
                             [roc_auc_score(y[g == k], b_[g == k]) - roc_auc_score(y[g == k], a_[g == k])
                              for a_, b_ in zip(pa_runs, pb_runs)])), 4)}
                for k in np.unique(g)}
    return {"n": int(len(d)), "events": int(y.sum()), "auroc": au, "status": gate1_status(au),
            "auprc": paired_boot(y, pa, pb, average_precision_score),
            "per_repeat_delta_auroc": per_repeat, "per_fold": per_fold}


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    feat = pd.read_parquet(DATA_DIR / "features.parquet").set_index("hadm_id")
    dyn = dynamics_features(load_events(cohort))
    base = [c for c in feat.columns if c not in ("mortality", "split")]
    lab = outcome_labels(cohort)["invasive_ventilation"]
    meta = cohort[["hadm_id", "stay_id", "pred_time", "first_careunit", "anchor_year_group"]]
    meta = meta[meta["hadm_id"].isin(lab["hadm_id"]) & ~meta["hadm_id"].isin(icu_exit_ids(cohort))]
    conn = psycopg2.connect(dbname=DB.name, host=DB.host, port=DB.port, user=DB.user)
    with conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE cohort (stay_id bigint, pred_time timestamp)")
        cur.executemany("INSERT INTO cohort VALUES (%s, %s)",
                        [(int(s), t.to_pydatetime()) for s, t in zip(meta["stay_id"], meta["pred_time"])])
        cur.execute("ANALYZE cohort")
        code = pd.read_sql(SQL_CODE, conn)
    meta = meta.merge(code, on="stay_id", how="left")
    limiting = meta["code_status"].isin(LIMITING)
    intermediate = meta["first_careunit"].isin(INTERMEDIATE)
    d = feat.join(dyn).loc[meta["hadm_id"]].copy()
    d["y"] = lab.set_index("hadm_id").loc[meta["hadm_id"], "event"].values
    d["anchor_year_group"] = meta["anchor_year_group"].values
    keep = (~limiting & ~intermediate).values
    a, b = base, base + list(dyn.columns)
    res: Dict[str, object] = {
        "description": "Post hoc cross-fitted Gate 1, ventilation, in ICU (plan/posthoc-crossfit-refined.md). "
                       "Aggregate results only.",
        "exclusions": {"in_icu_n": int(len(d)), "in_icu_events": int(d["y"].sum()),
                       "limiting_code": int(limiting.sum()), "limiting_code_events": int(d["y"].values[limiting.values].sum()),
                       "intermediate_unit": int(intermediate.sum()),
                       "intermediate_events": int(d["y"].values[intermediate.values].sum()),
                       "both": int((limiting & intermediate).sum())},
        "P_refined": estimate(d[keep], a, b),
        "S1_unrefined": estimate(d, a, b),
    }
    json.dump(res, open(OUT / "posthoc_crossfit.json", "w"), indent=2)
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
