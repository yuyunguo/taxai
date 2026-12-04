"""C133 follow-up: invasive ventilation starting in a later ICU stay within the outcome window.

Aggregate counts only (descriptive; no models). The outcome is ascertained within the index ICU
stay; this counts ventilation-eligible patients whose invasive ventilation started in the window
(prediction time, prediction time + 24 h] during a different ICU stay of the same admission.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.c133_later_stays [OUT.json]
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict

import pandas as pd
import psycopg2

from .c133_counts import SQL_PRIOR, SQL_STAYS
from .config import DATA_DIR, DB

logger = logging.getLogger(__name__)

SQL_LATER = """
SELECT c.stay_id,
       COUNT(DISTINCT j.stay_id) FILTER (WHERE j.intime <= c.pred_time + interval '24 hours'
                                          AND j.outtime > c.pred_time) AS other_stays_in_window,
       MAX(CASE WHEN v.ventilation_status = 'InvasiveVent' AND v.starttime > c.pred_time
                     AND v.starttime <= c.pred_time + interval '24 hours' THEN 1 ELSE 0 END) AS later_event
FROM cohort c
JOIN mimic_icu.icustays j ON j.hadm_id = c.hadm_id AND j.stay_id <> c.stay_id
LEFT JOIN mimic_derived.ventilation v ON v.stay_id = j.stay_id
GROUP BY c.stay_id
"""


def counts(df: pd.DataFrame) -> Dict[str, int]:
    return {"n": int(len(df)), "other_icu_stay_in_window": int((df["other_stays_in_window"] > 0).sum()),
            "later_stay_vent_event": int(df["later_event"].sum()),
            "index_stay_event": int(df["event"].sum())}


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / "v4" / "c133_later_stays.json"
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")[["hadm_id", "stay_id", "pred_time", "split"]]
    conn = psycopg2.connect(dbname=DB.name, host=DB.host, port=DB.port, user=DB.user)
    with conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE cohort (hadm_id bigint, stay_id bigint, pred_time timestamp)")
        cur.executemany("INSERT INTO cohort VALUES (%s, %s, %s)",
                        [(int(h), int(s), t.to_pydatetime())
                         for h, s, t in zip(cohort["hadm_id"], cohort["stay_id"], cohort["pred_time"])])
        stays = pd.read_sql(SQL_STAYS, conn)
        prior = pd.read_sql(SQL_PRIOR["vent"], conn)
        later = pd.read_sql(SQL_LATER, conn)
    d = cohort.merge(stays[["stay_id", "outtime"]], on="stay_id", how="left")
    d["left"] = d["outtime"] <= d["pred_time"]
    d = d.merge(prior, on="stay_id", how="left").fillna({"prior": 0, "event": 0})
    d = d[d["prior"] == 0].merge(later, on="stay_id", how="left").fillna({"other_stays_in_window": 0, "later_event": 0})
    res: Dict[str, object] = {
        "description": "Ventilation-eligible patients: invasive ventilation starting within the 24-h window in a "
                       "different ICU stay of the same admission (not counted by the index-stay outcome). Aggregate only.",
        "left_icu_before_pred": counts(d[d["left"]]),
        "in_icu_at_pred": counts(d[~d["left"]]),
        "test_left": counts(d[d["left"] & (d["split"] == "test")]),
        "test_in_icu": counts(d[~d["left"] & (d["split"] == "test")]),
    }
    s = pd.read_csv(DATA_DIR / "v4" / "imv_sample.csv")[["hadm_id", "level", "y"]]
    g = d.merge(s, on="hadm_id", how="inner")
    res["gate2_sample"] = {f"{lvl}_y{y}": {"n": int(len(x)), "left": int(x["left"].sum()),
                                           "later_stay_vent_event": int(x["later_event"].sum()),
                                           "later_stay_vent_event_among_left": int(x.loc[x["left"], "later_event"].sum())}
                           for (lvl, y), x in g.groupby(["level", "y"])}
    out.write_text(json.dumps(res, indent=2))
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
