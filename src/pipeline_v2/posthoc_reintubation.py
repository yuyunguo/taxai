"""Post hoc: including patients extubated before the prediction time (reintubation).

Spec: plan/posthoc-reintubation.md (hashed before computation). R0-R3 as defined there.
Writes aggregate results only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.posthoc_reintubation
"""

import json
import logging
from typing import Dict, List

import pandas as pd
from sqlalchemy import create_engine, text

from .build import load_events
from .config import DATA_DIR, DB
from .gate1_outcomes import outcome_labels
from .gate2_v4 import OUT
from .info_ceiling import dynamics_features
from .posthoc_c133 import gate1, gate1_status, icu_exit_ids

logger = logging.getLogger(__name__)

SQL_EXTUBATED = """
SELECT c.stay_id,
       BOOL_OR(v.ventilation_status = 'Tracheostomy' AND v.starttime <= c.pred_time) AS prior_trach,
       BOOL_OR(v.ventilation_status = 'InvasiveVent' AND v.starttime <= c.pred_time) AS prior_vent,
       BOOL_OR(v.starttime <= c.pred_time AND COALESCE(v.endtime, 'infinity'::timestamp) > c.pred_time) AS ongoing,
       BOOL_OR(v.ventilation_status = 'InvasiveVent' AND v.starttime > c.pred_time
               AND v.starttime <= c.pred_time + interval '24 hours') AS event
FROM cohort c JOIN mimic_derived.ventilation v ON v.stay_id = c.stay_id
WHERE v.ventilation_status IN ('InvasiveVent', 'Tracheostomy')
GROUP BY c.stay_id
"""


def extubated_labels(cohort: pd.DataFrame) -> pd.DataFrame:
    """hadm_id, split, event for patients extubated before the prediction time."""
    engine = create_engine(DB.uri)
    with engine.connect() as conn:
        conn.execute(text("CREATE TEMP TABLE cohort (stay_id bigint, pred_time timestamp)"))
        conn.execute(text("INSERT INTO cohort VALUES (:s, :t)"),
                     [{"s": int(s), "t": t.to_pydatetime()} for s, t in zip(cohort["stay_id"], cohort["pred_time"])])
        v = pd.read_sql(text(SQL_EXTUBATED), conn)
    ext = v[v["prior_vent"] & ~v["prior_trach"] & ~v["ongoing"]]
    df = cohort[["hadm_id", "stay_id", "split"]].merge(ext, on="stay_id", how="inner")
    return df[["hadm_id", "split"]].assign(event=df["event"].astype(int))


def counts(lab: pd.DataFrame) -> Dict[str, object]:
    return {"n": int(len(lab)), "events": int(lab["event"].sum()),
            "by_split": {s: {"n": int(len(g)), "events": int(g["event"].sum())} for s, g in lab.groupby("split")}}


def run(d: pd.DataFrame, a: List[str], b: List[str]) -> Dict[str, object]:
    res, _ = gate1(d, {"A": a, "B": b})
    res.pop("ablation_auroc", None)
    res["gate1_status"] = gate1_status(res["B_auroc"])
    return res


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    feat = pd.read_parquet(DATA_DIR / "features.parquet").set_index("hadm_id")
    dyn = dynamics_features(load_events(cohort))
    base = [c for c in feat.columns if c not in ("mortality", "split")]
    exit_ids = icu_exit_ids(cohort)

    current = outcome_labels(cohort)["invasive_ventilation"].assign(prior_vent=0)
    ext = extubated_labels(cohort).assign(prior_vent=1)
    both = pd.concat([current, ext], ignore_index=True)

    def frame(lab: pd.DataFrame) -> pd.DataFrame:
        d = feat.join(dyn).loc[lab["hadm_id"]].copy()
        d["y"] = lab["event"].values
        d["prior_vent"] = lab["prior_vent"].values
        return d

    d_ext, d_both = frame(ext), frame(both)
    def in_icu(d: pd.DataFrame) -> pd.DataFrame:
        return d[~d.index.isin(exit_ids)]

    a2, b2 = base + ["prior_vent"], base + ["prior_vent"] + list(dyn.columns)
    ext_icu = ext[~ext["hadm_id"].isin(exit_ids)]
    res: Dict[str, object] = {
        "description": "Post hoc: patients extubated before the prediction time (plan/posthoc-reintubation.md). "
                       "Aggregate results only.",
        "R0_counts": {"extubated_all": counts(ext), "extubated_in_icu": counts(ext_icu)},
        "R1_extubated_in_icu": run(in_icu(d_ext), base, base + list(dyn.columns)),
        "R2_combined_in_icu": run(in_icu(d_both), a2, b2),
        "R3_combined_all": run(d_both, a2, b2),
    }
    json.dump(res, open(OUT / "posthoc_reintubation.json", "w"), indent=2)
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
