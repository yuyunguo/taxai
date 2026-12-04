"""Post hoc: blood-gas presence as a trivial baseline in the Gate 2 sample.

Spec: plan/posthoc-bg-presence.md (hashed before computation). B1-B5 as defined there.
Writes aggregate results only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.posthoc_bg
"""

import json
import logging
from typing import Dict

import pandas as pd

from .config import DATA_DIR
from .gate2_v4 import OUT, _trajectories
from .gate2_v4_analysis import SCORE, boot_auroc, load_cache, verdict
from .posthoc_c133 import icu_exit_ids
from .posthoc_v4_gate2 import EXPLAINERS

logger = logging.getLogger(__name__)
BLOOD_GASES = ("pH", "pCO2", "Base_Excess", "Calculated_Total_CO2")


def bg_scores(ids: pd.Series, trajs: Dict[int, dict]) -> pd.DataFrame:
    """bg_any and bg_count from the explainer input events of each case."""
    rows = []
    for h in ids:
        n = sum(e["type"] == "lab" and e["label"] in BLOOD_GASES for e in trajs[int(h)]["events"])
        rows.append({"hadm_id": int(h), "bg_any": int(n > 0), "bg_count": n})
    return pd.DataFrame(rows)


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    exit_ids = icu_exit_ids(cohort)
    cases = pd.read_csv(OUT / "imv_sample.csv")
    d = cases.merge(bg_scores(cases["hadm_id"], _trajectories()), on="hadm_id")
    d["icu_exit"] = d["hadm_id"].isin(exit_ids)
    low = d[d["level"] == "LOW"]
    keep = low[~low["icu_exit"]]
    y = keep["y"].values

    res: Dict[str, object] = {"description": "Post hoc blood-gas presence baseline (plan/posthoc-bg-presence.md). "
                                             "Aggregate results only.",
                              "B1_low_all": {"n": int(len(low)), "events": int(low["y"].sum()),
                                             "bg_any": boot_auroc(low["y"].values, low["bg_any"].values)},
                              "B2_low_in_icu": {"n": int(len(keep)), "events": int(y.sum()),
                                                "bg_any_events": int(keep.loc[keep["y"] == 1, "bg_any"].sum()),
                                                "bg_any_nonevents": int(keep.loc[keep["y"] == 0, "bg_any"].sum()),
                                                "bg_any": boot_auroc(y, keep["bg_any"].values)},
                              "B3_low_in_icu_count": boot_auroc(y, keep["bg_count"].values.astype(float))}

    bg = keep["bg_any"].values.astype(float)
    b4: Dict[str, object] = {"minus_rule_control": boot_auroc(y, bg, keep["rule_score"].values.astype(float))}
    for model in EXPLAINERS:
        cache = load_cache(OUT / f"gen_imv_{model.replace(':', '_').replace('.', '')}.jsonl")
        texts = [cache.get(("taxai", int(h))) for h in keep["hadm_id"]]
        if any(t is None for t in texts):
            continue
        s = pd.Series([verdict(t) for t in texts]).map(SCORE).fillna(0).values.astype(float)
        b4[f"minus_{model}_taxai"] = boot_auroc(y, bg, s)
    res["B4_paired_in_icu"] = b4

    ex = low[low["icu_exit"]]
    high = d[d["level"] == "HIGH"]
    res["B5_descriptive"] = {"icu_exit_low_n": int(len(ex)), "icu_exit_low_events": int(ex["y"].sum()),
                             "icu_exit_low_bg_any": int(ex["bg_any"].sum()),
                             "high_bg_any": boot_auroc(high["y"].values, high["bg_any"].values)}
    json.dump(res, open(OUT / "posthoc_bg.json", "w"), indent=2)
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
