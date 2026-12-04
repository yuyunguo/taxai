"""Timing of invasive ventilation among patients excluded from the ventilation task.

Aggregate counts only (descriptive; no models). Patients with invasive ventilation or a
tracheostomy starting at or before the prediction time (ICU admission + 24 h) were excluded from
the ventilation task. This counts them by when that ventilation first started relative to ICU
admission, whether it had ended by the prediction time, and first care unit.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.vent_exclusion_timing [OUT.json]
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import psycopg2

from .config import DATA_DIR, DB

logger = logging.getLogger(__name__)

SQL = """
SELECT c.stay_id,
       MIN(v.starttime) AS first_start,
       MAX(v.endtime) AS last_end,
       BOOL_OR(v.ventilation_status = 'Tracheostomy') AS any_trach
FROM cohort c JOIN mimic_derived.ventilation v ON v.stay_id = c.stay_id
WHERE v.ventilation_status IN ('InvasiveVent', 'Tracheostomy') AND v.starttime <= c.pred_time
GROUP BY c.stay_id
"""
BINS = [-np.inf, 0, 1, 6, 24.0001]
BIN_LABELS = ["at_or_before_icu_admission", "0_to_1h", "1_to_6h", "6_to_24h"]


def summarize(d: pd.DataFrame) -> Dict[str, object]:
    return {"n": int(len(d)),
            "first_start": {k: int(v) for k, v in d["bin"].value_counts().reindex(BIN_LABELS, fill_value=0).items()},
            "ventilation_ended_by_prediction_time": int(d["ended"].sum()),
            "any_tracheostomy": int(d["any_trach"].sum())}


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / "v4" / "vent_exclusion_timing.json"
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")[["stay_id", "intime", "pred_time", "first_careunit"]]
    conn = psycopg2.connect(dbname=DB.name, host=DB.host, port=DB.port, user=DB.user)
    with conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE cohort (stay_id bigint, pred_time timestamp)")
        cur.executemany("INSERT INTO cohort VALUES (%s, %s)",
                        [(int(s), t.to_pydatetime()) for s, t in zip(cohort["stay_id"], cohort["pred_time"])])
        v = pd.read_sql(SQL, conn)
    d = cohort.merge(v, on="stay_id", how="inner")
    hours = (d["first_start"] - d["intime"]).dt.total_seconds() / 3600
    d["bin"] = pd.cut(hours, BINS, labels=BIN_LABELS, right=True).astype(str)
    d["ended"] = d["last_end"] <= d["pred_time"]
    d["cvicu"] = d["first_careunit"].str.contains("CVICU", na=False)
    res: Dict[str, object] = {
        "description": "Patients excluded from the ventilation task for invasive ventilation or tracheostomy "
                       "starting at or before the prediction time: timing relative to ICU admission. Aggregate only.",
        "cohort_n": int(len(cohort)),
        "excluded": summarize(d),
        "excluded_cvicu": summarize(d[d["cvicu"]]),
        "excluded_other_units": summarize(d[~d["cvicu"]]),
        "hours_first_start_quantiles": [round(float(q), 2) for q in np.nanpercentile(hours, [10, 25, 50, 75, 90])],
        "cohort_cvicu_n": int(cohort["first_careunit"].str.contains("CVICU", na=False).sum()),
    }
    out.write_text(json.dumps(res, indent=2))
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
