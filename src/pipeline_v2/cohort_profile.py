"""Descriptive profile of the ventilation-eligible cohort (phase 1 of cohort refinement).

Aggregate counts and event rates only; no models and no trajectory-gain estimates, so that any
refinement criteria are chosen on clinical and ascertainment grounds, not on Gate 1 results.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.cohort_profile
"""

import json
import logging
from typing import Dict

import numpy as np
import pandas as pd
import psycopg2

from .config import DATA_DIR, DB
from .gate1_outcomes import outcome_labels
from .posthoc_c133 import icu_exit_ids

logger = logging.getLogger(__name__)

SQL_CODE = """
SELECT DISTINCT ON (c.stay_id) c.stay_id, ce.value AS code_status
FROM cohort c JOIN mimic_icu.chartevents ce ON ce.stay_id = c.stay_id
WHERE ce.itemid = 223758 AND ce.charttime <= c.pred_time
ORDER BY c.stay_id, ce.charttime DESC
"""
SQL_SUPPORT = """
SELECT DISTINCT ON (c.stay_id) c.stay_id, v.ventilation_status AS support
FROM cohort c JOIN mimic_derived.ventilation v ON v.stay_id = c.stay_id
WHERE v.ventilation_status IN ('SupplementalOxygen', 'HFNC', 'NonInvasiveVent')
  AND v.starttime <= c.pred_time AND COALESCE(v.endtime, 'infinity'::timestamp) > c.pred_time - interval '2 hours'
ORDER BY c.stay_id, CASE v.ventilation_status WHEN 'NonInvasiveVent' THEN 1 WHEN 'HFNC' THEN 2 ELSE 3 END
"""
SQL_EVENT = """
SELECT DISTINCT ON (c.stay_id) c.stay_id,
       EXTRACT(EPOCH FROM v.starttime - c.pred_time) / 3600 AS h_to_event,
       EXTRACT(EPOCH FROM v.endtime - v.starttime) / 3600 AS episode_h
FROM cohort c JOIN mimic_derived.ventilation v ON v.stay_id = c.stay_id
WHERE v.ventilation_status = 'InvasiveVent' AND v.starttime > c.pred_time
  AND v.starttime <= c.pred_time + interval '24 hours'
ORDER BY c.stay_id, v.starttime
"""


def rate_table(d: pd.DataFrame, col: str) -> Dict[str, Dict[str, float]]:
    g = d.groupby(col, dropna=False)["y"]
    return {str(k): {"n": int(v.size), "events": int(v.sum()), "rate": round(float(v.mean()), 4)} for k, v in g}


def code_group(v: object) -> str:
    if not isinstance(v, str):
        return "not charted"
    if "Comfort" in v:
        return "comfort measures only"
    if "DNI" in v:
        return "DNI (incl. DNR/DNI)"
    if "DNR" in v:
        return "DNR only"
    return "full code"


def profile(d: pd.DataFrame) -> Dict[str, object]:
    ev = d[d["y"] == 1]
    return {
        "n": int(len(d)), "events": int(d["y"].sum()),
        "by_split": rate_table(d, "split"), "by_year_group": rate_table(d, "anchor_year_group"),
        "by_first_careunit": rate_table(d, "first_careunit"), "by_admission_type": rate_table(d, "admission_type"),
        "by_code_status": rate_table(d, "code"), "by_support_at_pred": rate_table(d, "support"),
        "by_lab_count_quartile": rate_table(d, "lab_q"),
        "events_hours_to_start": {k: int(v) for k, v in pd.cut(
            ev["h_to_event"], [0, 1, 2, 6, 12, 24.001], right=True).astype(str).value_counts().sort_index().items()},
        "events_episode_hours": {k: int(v) for k, v in pd.cut(
            ev["episode_h"].fillna(np.inf), [0, 2, 6, 24, np.inf], right=False).astype(str).value_counts().sort_index().items()},
    }


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    feat = pd.read_parquet(DATA_DIR / "features.parquet")
    lab = outcome_labels(cohort)["invasive_ventilation"]
    d = cohort.merge(lab[["hadm_id", "event"]], on="hadm_id", how="inner").rename(columns={"event": "y"})
    conn = psycopg2.connect(dbname=DB.name, host=DB.host, port=DB.port, user=DB.user)
    with conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE cohort (stay_id bigint, pred_time timestamp)")
        cur.executemany("INSERT INTO cohort VALUES (%s, %s)",
                        [(int(s), t.to_pydatetime()) for s, t in zip(d["stay_id"], d["pred_time"])])
        cur.execute("ANALYZE cohort")
        code, sup, evt = (pd.read_sql(q, conn) for q in (SQL_CODE, SQL_SUPPORT, SQL_EVENT))
    d = d.merge(code, on="stay_id", how="left").merge(sup, on="stay_id", how="left").merge(evt, on="stay_id", how="left")
    d["code"] = d["code_status"].map(code_group)
    d["support"] = d["support"].fillna("none charted")
    counts = feat.set_index("hadm_id")[[c for c in feat.columns if c.endswith("_count")]].sum(axis=1)
    d["lab_q"] = pd.qcut(d["hadm_id"].map(counts), 4, labels=["Q1 (fewest)", "Q2", "Q3", "Q4 (most)"]).astype(str)
    exit_ids = icu_exit_ids(cohort)
    in_icu = ~d["hadm_id"].isin(exit_ids)
    res = {"description": "Descriptive profile of the ventilation-eligible cohort; aggregate only, no models.",
           "in_icu": profile(d[in_icu]), "all_eligible": {"n": int(len(d)), "events": int(d["y"].sum())},
           "check_events_match_registered": int(d["y"].sum()) == 808}
    out = DATA_DIR / "v4" / "cohort_profile.json"
    out.write_text(json.dumps(res, indent=2))
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
