"""Post hoc sensitivity: Gate 1 with blood gases in models A and B.

Spec: plan/posthoc-bg-models.md (hashed before computation). G1-G4 as defined there.
Writes aggregate results only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.posthoc_bg_models
"""

import json
import logging
from typing import Dict, List, Tuple

import pandas as pd

from .build import _series_features, load_events
from .config import DATA_DIR
from .gate1_outcomes import outcome_labels
from .gate2_v4 import OUT
from .info_ceiling import _slope, dynamics_features
from .posthoc_c133 import gate1, gate1_status, icu_exit_ids

logger = logging.getLogger(__name__)
BLOOD_GASES: Tuple[str, ...] = ("pH", "pCO2", "Base_Excess", "Calculated_Total_CO2")


def bg_dynamics(lab: pd.DataFrame) -> pd.DataFrame:
    """Model B's nine dynamics statistics (info_ceiling.dynamics_features) for the blood gases."""
    d = lab[lab["label"].isin(BLOOD_GASES)][["hadm_id", "label", "t", "value"]].dropna()
    d = d.sort_values(["hadm_id", "label", "t"]).reset_index(drop=True)
    g = d.groupby(["hadm_id", "label"])
    f = pd.DataFrame({
        "early_mean": d[d["t"] < 6].groupby(["hadm_id", "label"])["value"].mean(),
        "late_mean": d[d["t"] >= 18].groupby(["hadm_id", "label"])["value"].mean(),
        "accel": _slope(d[d["t"] >= 12]) - _slope(d[d["t"] < 12]),
        "volatility": d.assign(dv=g["value"].diff().abs()).groupby(["hadm_id", "label"])["dv"].mean(),
        "time_since_last": 24 - g["t"].max(),
        "t_of_max": d.loc[g["value"].idxmax(), ["hadm_id", "label", "t"]].set_index(["hadm_id", "label"])["t"],
        "t_of_min": d.loc[g["value"].idxmin(), ["hadm_id", "label", "t"]].set_index(["hadm_id", "label"])["t"],
        "n_last12": d[d["t"] >= 12].groupby(["hadm_id", "label"]).size(),
    })
    f["late_minus_early"] = f["late_mean"] - f["early_mean"]
    f["n_last12"] = f["n_last12"].fillna(0)
    wide = f.unstack("label")
    wide.columns = [f"{lab}_dyn_{stat}" for stat, lab in wide.columns]
    return wide


def compare(d: pd.DataFrame, a: List[str], b: List[str]) -> Dict[str, object]:
    res, _ = gate1(d, {"A": a, "B": b})
    res["gate1_status"] = gate1_status(res["B_auroc"])
    return res


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    feat = pd.read_parquet(DATA_DIR / "features.parquet").set_index("hadm_id")
    ev = load_events(cohort)
    dyn = dynamics_features(ev)
    bg_agg = _series_features(ev["lab"], BLOOD_GASES).reindex(feat.index)
    for c in [c for c in bg_agg.columns if c.endswith("_count")]:
        bg_agg[c] = bg_agg[c].fillna(0)
    bg_dyn = bg_dynamics(ev["lab"]).reindex(feat.index)
    bg_agg = bg_agg.loc[:, bg_agg.notna().any()]
    bg_dyn = bg_dyn.loc[:, bg_dyn.notna().any()]

    base = [c for c in feat.columns if c not in ("mortality", "split")]
    a_cols, b_cols = base, base + list(dyn.columns)
    a2_cols = base + list(bg_agg.columns)
    b2_cols = a2_cols + list(dyn.columns) + list(bg_dyn.columns)

    lab = outcome_labels(cohort)["invasive_ventilation"]
    d = feat.join(dyn).join(bg_agg).join(bg_dyn).loc[lab["hadm_id"]].copy()
    d["y"] = lab["event"].values
    exit_ids = icu_exit_ids(cohort)
    icu = d[~d.index.isin(exit_ids)]

    res: Dict[str, object] = {
        "description": "Post hoc Gate 1 sensitivity with blood gases in models A and B "
                       "(plan/posthoc-bg-models.md). Aggregate results only.",
        "n_features": {"A": len(a_cols), "B": len(b_cols), "A_prime": len(a2_cols), "B_prime": len(b2_cols),
                       "bg_agg": int(bg_agg.shape[1]), "bg_dyn": int(bg_dyn.shape[1])},
        "G1_icu_Bprime_vs_Aprime": compare(icu, a2_cols, b2_cols),
        "G2_icu_Aprime_vs_A": compare(icu, a_cols, a2_cols),
        "G3_icu_Bprime_vs_B": compare(icu, b_cols, b2_cols),
        "G4_all_Bprime_vs_Aprime": compare(d, a2_cols, b2_cols),
    }
    for k in ("G1_icu_Bprime_vs_Aprime", "G2_icu_Aprime_vs_A", "G3_icu_Bprime_vs_B", "G4_all_Bprime_vs_Aprime"):
        res[k].pop("ablation_auroc", None)
    json.dump(res, open(OUT / "posthoc_bg_models.json", "w"), indent=2)
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
