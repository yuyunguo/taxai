"""Study 2 population and cross-fitted predictions (workstation only; needs MIMIC-IV).

Same population and cross-fitting as plan/study2-step0-feasibility.md: ventilation-eligible patients
in the ICU at the prediction time, refined on clinical grounds; models A and B cross-fitted over the
anchor-year groups, five repeats averaged.
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
import psycopg2

from src.pipeline_v2.build import load_events
from src.pipeline_v2.cohort_profile import SQL_CODE
from src.pipeline_v2.config import DATA_DIR, DB
from src.pipeline_v2.gate1_outcomes import outcome_labels
from src.pipeline_v2.info_ceiling import dynamics_features
from src.pipeline_v2.posthoc_c133 import icu_exit_ids
from src.pipeline_v2.posthoc_crossfit import INTERMEDIATE, LIMITING, SEEDS, crossfit

logger = logging.getLogger(__name__)


def refined_population(cohort: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Feature frame (index hadm_id) with y and anchor_year_group, plus model A and B columns."""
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
    logger.info(f"refined population {len(d):,}; events {int(d['y'].sum())}")
    return d, base, base + list(dyn.columns)


def crossfit_predictions(d: pd.DataFrame, a: List[str], b: List[str]) -> pd.DataFrame:
    """Out-of-fold pA and pB averaged over SEEDS, clipped away from 0 and 1."""
    pa = np.mean([crossfit(d, a, s) for s in SEEDS], axis=0)
    pb = np.mean([crossfit(d, b, s) for s in SEEDS], axis=0)
    return pd.DataFrame({"y": d["y"].values, "anchor_year_group": d["anchor_year_group"].values,
                         "pA": np.clip(pa, 1e-6, 1 - 1e-6), "pB": np.clip(pb, 1e-6, 1 - 1e-6)}, index=d.index)
