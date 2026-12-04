"""C133: patients out of the index ICU stay at the prediction time (aggregate counts only).

Prints and writes aggregate JSON only. Run 2026-12-03 as a standalone script with the default
database settings; packaged here as a module. The password comes from PGPASSWORD or ~/.pgpass.

Usage:
    python -m src.pipeline_v2.c133_counts [OUT.json]
"""
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import psycopg2

from .config import DATA_DIR, DB

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DATA = DATA_DIR
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("c133_counts.json")

SQL_STAYS = """
SELECT c.stay_id, i.outtime,
       EXISTS (SELECT 1 FROM mimic_icu.icustays j
               WHERE j.hadm_id = i.hadm_id AND j.stay_id <> i.stay_id
                 AND j.intime > i.outtime AND j.intime <= c.pred_time + interval '24 hours') AS other_stay_24h
FROM cohort c JOIN mimic_icu.icustays i ON i.stay_id = c.stay_id
"""
SQL_PRIOR = {
    "vent": """SELECT c.stay_id,
                 MAX(CASE WHEN v.starttime <= c.pred_time THEN 1 ELSE 0 END) AS prior,
                 MAX(CASE WHEN v.ventilation_status = 'InvasiveVent' AND v.starttime > c.pred_time
                          AND v.starttime <= c.pred_time + interval '24 hours' THEN 1 ELSE 0 END) AS event
               FROM cohort c JOIN mimic_derived.ventilation v ON v.stay_id = c.stay_id
               WHERE v.ventilation_status IN ('InvasiveVent', 'Tracheostomy') GROUP BY c.stay_id""",
    "norepi": """SELECT c.stay_id,
                 MAX(CASE WHEN n.starttime <= c.pred_time THEN 1 ELSE 0 END) AS prior,
                 MAX(CASE WHEN n.starttime > c.pred_time
                          AND n.starttime <= c.pred_time + interval '24 hours' THEN 1 ELSE 0 END) AS event
               FROM cohort c JOIN mimic_derived.norepinephrine n ON n.stay_id = c.stay_id GROUP BY c.stay_id""",
}


def summarize(df: pd.DataFrame, label: str) -> dict:
    """Counts of patients out of the ICU at the prediction time, overall and by split/outcome."""
    res = {"n": int(len(df)), "left_icu_before_pred": int(df["left"].sum()),
           "by_split": {s: {"n": int(len(g)), "left": int(g["left"].sum())} for s, g in df.groupby("split")}}
    if "event" in df:
        res["events"] = int(df["event"].sum())
        res["events_among_left"] = int(df.loc[df["left"], "event"].sum())
        res["other_icu_stay_within_24h_after_pred_among_left"] = int(df.loc[df["left"], "other_stay_24h"].sum())
    logger.info(f"{label}: {res}")
    return res


def main() -> None:
    cohort = pd.read_parquet(DATA / "cohort.parquet")[["hadm_id", "stay_id", "pred_time", "split"]]
    conn = psycopg2.connect(dbname=DB.name, host=DB.host, port=DB.port, user=DB.user)
    with conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE cohort (stay_id bigint, pred_time timestamp)")
        cur.executemany("INSERT INTO cohort VALUES (%s, %s)",
                        [(int(s), t.to_pydatetime()) for s, t in zip(cohort["stay_id"], cohort["pred_time"])])
        stays = pd.read_sql(SQL_STAYS, conn)
        prior = {k: pd.read_sql(q, conn) for k, q in SQL_PRIOR.items()}
    d = cohort.merge(stays, on="stay_id", how="left")
    d["left"] = d["outtime"] <= d["pred_time"]
    out = {"description": "C133 aggregate counts: patients whose index ICU stay ended at or before the "
                          "prediction time (ICU admission + 24 h); outcomes ascertained within the index stay.",
           "cohort": summarize(d, "cohort")}
    for k, p in prior.items():
        e = d.merge(p, on="stay_id", how="left").fillna({"prior": 0, "event": 0})
        e = e[e["prior"] == 0].copy()
        e["event"] = e["event"].astype(int)
        out[f"{k}_eligible"] = summarize(e, f"{k}_eligible")
        if k == "vent":
            # model A LOW stratum in the test set and the Gate 2 sample
            s = pd.read_csv(DATA / "v4" / "imv_sample.csv")[["hadm_id", "level", "y"]]
            g = e.merge(s, on="hadm_id", how="inner")
            out["gate2_sample"] = {lvl: {
                "n": int(len(x)), "left": int(x["left"].sum()),
                "left_events": int(x.loc[x["left"], "y"].sum()),
                "left_nonevents": int((x["left"] & (x["y"] == 0)).sum())} for lvl, x in g.groupby("level")}
            logger.info(f"gate2_sample: {out['gate2_sample']}")
    OUT.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
