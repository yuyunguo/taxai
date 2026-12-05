"""Study 2, step 0: feasibility of a corrected explainer-ceiling test (no language models).

Spec: plan/study2-step0-feasibility.md (hashed before computation). Outcome-based metrics on the
calibration set (2017-2022) only; counts only on the reserve (2008-2016). Aggregate output only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.study2_feasibility
"""

import json
import logging
from typing import Dict

import numpy as np
import pandas as pd
import psycopg2
import statsmodels.api as sm
from scipy.stats import chi2, norm
from sklearn.metrics import roc_auc_score

from .build import load_events
from .cohort_profile import SQL_CODE
from .config import DATA_DIR, DB
from .gate1_outcomes import outcome_labels
from .gate2_v4 import OUT
from .info_ceiling import dynamics_features, paired_boot
from .posthoc_c133 import icu_exit_ids
from .posthoc_crossfit import INTERMEDIATE, LIMITING, SEEDS, crossfit

logger = logging.getLogger(__name__)
THRESHOLD = 0.0647
CALIB = ("2017 - 2019", "2020 - 2022")
N_BOOT, SEED = 1000, 42


def boot_auc(y: np.ndarray, s: np.ndarray) -> Dict[str, object]:
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return {"auroc": round(float(roc_auc_score(y, s)), 4), "ci95": np.percentile(vals, [2.5, 97.5]).round(4).tolist()}


def readouts(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, cuts: np.ndarray) -> Dict[str, object]:
    lr = np.log(pb / pa)
    c1 = np.where(pb > pa, 1, -1)
    c2 = np.where(lr >= cuts[1], 1, np.where(lr <= cuts[0], -1, 0))
    la, lb = np.log(pa / (1 - pa)), np.log(pb / (1 - pb))
    m0 = sm.Logit(y, sm.add_constant(la)).fit(disp=0)
    m1 = sm.Logit(y, sm.add_constant(np.column_stack([la, lb]))).fit(disp=0)
    lrt = 2 * (m1.llf - m0.llf)
    return {"n": int(len(y)), "events": int(y.sum()),
            "C1_rule_control": boot_auc(y, c1), "C2_best_ternary": boot_auc(y, c2),
            "C3_pB": boot_auc(y, pb), "C3_pA": boot_auc(y, pa),
            "C3_pB_minus_pA": paired_boot(y, pa, pb, roc_auc_score),
            "C4_added_info": {"lr_stat": round(float(lrt), 3), "p": float(chi2.sf(lrt, 1)),
                              "coef_logit_pB": round(float(m1.params[2]), 3)}}


def k_needed(auc: float, target_power: float, delta_null: float = 0.5) -> int:
    """Smallest events k (1:1 enriched) so the 95% CI of an AUROC excludes delta_null with given power."""
    for k in range(20, 5001, 10):
        q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
        se = np.sqrt((auc * (1 - auc) + (k - 1) * (q1 - auc ** 2) + (k - 1) * (q2 - auc ** 2)) / (k * k))
        if norm.cdf((auc - delta_null) / se - 1.96) >= target_power:
            return k
    return -1


def k_paired(auc: float, diff: float, power: float) -> int:
    """Events for a paired AUROC difference, conservatively assuming zero correlation."""
    for k in range(20, 5001, 10):
        q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
        se1 = np.sqrt((auc * (1 - auc) + (k - 1) * (q1 - auc ** 2) + (k - 1) * (q2 - auc ** 2)) / (k * k))
        if norm.cdf(abs(diff) / (np.sqrt(2) * se1) - 1.96) >= power:
            return k
    return -1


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
    meta = meta[~meta["code_status"].isin(LIMITING) & ~meta["first_careunit"].isin(INTERMEDIATE)]
    d = feat.join(dyn).loc[meta["hadm_id"]].copy()
    d["y"] = lab.set_index("hadm_id").loc[meta["hadm_id"], "event"].values
    d["anchor_year_group"] = meta["anchor_year_group"].values
    a, b = base, base + list(dyn.columns)
    pa = np.mean([crossfit(d, a, s) for s in SEEDS], axis=0)
    pb = np.mean([crossfit(d, b, s) for s in SEEDS], axis=0)
    d["pA"], d["pB"] = np.clip(pa, 1e-6, 1 - 1e-6), np.clip(pb, 1e-6, 1 - 1e-6)
    d["low"] = d["pA"] < THRESHOLD
    used = set(pd.read_csv(DATA_DIR / "v4" / "imv_sample.csv")["hadm_id"].astype(int))
    calib = d[d["anchor_year_group"].isin(CALIB) & d["low"]]
    reserve = d[~d["anchor_year_group"].isin(CALIB)]
    y, cpa, cpb = calib["y"].values, calib["pA"].values, calib["pB"].values
    cuts = np.percentile(np.log(cpb / cpa), [100 / 3, 200 / 3])
    rng = np.random.default_rng(11)
    ev, ne = np.where(y == 1)[0], np.where(y == 0)[0]
    enr = np.concatenate([ev, rng.choice(ne, size=len(ev), replace=False)])
    full = readouts(y, cpa, cpb, cuts)
    res: Dict[str, object] = {
        "description": "Study 2 step 0 feasibility (plan/study2-step0-feasibility.md). Aggregate only; "
                       "reserve counts only.",
        "population": {"n": int(len(d)), "events": int(d["y"].sum()), "share_low": round(float(d["low"].mean()), 4)},
        "calibration_low_full": full,
        "calibration_low_enriched": readouts(y[enr], cpa[enr], cpb[enr], cuts),
        "reserve_counts": {"n": int(len(reserve)), "low_n": int(reserve["low"].sum()),
                           "low_events": int(reserve.loc[reserve["low"], "y"].sum()),
                           "high_events": int(reserve.loc[~reserve["low"], "y"].sum()),
                           "in_study1_samples": int(reserve.index.isin(used).sum())},
        "calibration_in_study1_samples": int(calib.index.isin(used).sum()),
    }
    c1, c3 = full["C1_rule_control"]["auroc"], full["C3_pB"]["auroc"]
    res["power"] = {"k_events_C1_ci_excludes_0.5_power90": k_needed(c1, 0.90) if c1 > 0.5 else None,
                    "k_events_C3_ci_excludes_0.5_power90": k_needed(c3, 0.90) if c3 > 0.5 else None,
                    "k_events_paired_diff_0.05_power80": k_paired(max(c1, 0.5), 0.05, 0.80)}
    json.dump(res, open(OUT / "study2_feasibility.json", "w"), indent=2)
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
