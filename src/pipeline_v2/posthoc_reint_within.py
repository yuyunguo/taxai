"""Post hoc: score the pooled reintubation Gate 1 models within each group.

Spec: plan/posthoc-reint-within.md (hashed before computation). Refits the R2/R3 models of
posthoc_reintubation.py exactly and evaluates their test-set predictions within the eligible and
extubated groups. Writes aggregate results only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.posthoc_reint_within
"""

import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .build import load_events
from .config import DATA_DIR
from .gate1_outcomes import outcome_labels
from .gate2_v4 import OUT
from .info_ceiling import dynamics_features, paired_boot
from .posthoc_c133 import gate1, gate1_status, icu_exit_ids
from .posthoc_reintubation import extubated_labels

logger = logging.getLogger(__name__)


def within(d: pd.DataFrame, a: List[str], b: List[str]) -> Dict[str, object]:
    """Fit pooled A and B on d; return pooled and within-group test-set comparisons."""
    res, preds = gate1(d, {"A": a, "B": b})
    test = d[d["split"] == "test"]
    y, g = test["y"].values, test["prior_vent"].values
    pa, pb = preds["A"]["test"], preds["B"]["test"]
    out: Dict[str, object] = {"pooled_auroc": res["B_auroc"], "pooled_status": gate1_status(res["B_auroc"])}
    for name, m in (("eligible", g == 0), ("extubated", g == 1)):
        au = paired_boot(y[m], pa[m], pb[m], roc_auc_score)
        out[name] = {"n_test": int(m.sum()), "events_test": int(y[m].sum()), "auroc": au,
                     "auprc": paired_boot(y[m], pa[m], pb[m], average_precision_score),
                     "status": gate1_status(au)}
    out["group_indicator_auroc"] = round(float(roc_auc_score(y, g)), 4)
    out["event_rate_test"] = {"eligible": round(float(y[g == 0].mean()), 4),
                              "extubated": round(float(y[g == 1].mean()), 4)}
    out["mean_pred_test"] = {k: {"eligible": round(float(np.mean(p[g == 0])), 4),
                                 "extubated": round(float(np.mean(p[g == 1])), 4)}
                             for k, p in (("A", pa), ("B", pb))}
    return out


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    feat = pd.read_parquet(DATA_DIR / "features.parquet").set_index("hadm_id")
    dyn = dynamics_features(load_events(cohort))
    base = [c for c in feat.columns if c not in ("mortality", "split")]
    exit_ids = icu_exit_ids(cohort)
    current = outcome_labels(cohort)["invasive_ventilation"].assign(prior_vent=0)
    ext = extubated_labels(cohort).assign(prior_vent=1)
    both = pd.concat([current, ext], ignore_index=True)
    d = feat.join(dyn).loc[both["hadm_id"]].copy()
    d["y"] = both["event"].values
    d["prior_vent"] = both["prior_vent"].values
    a2, b2 = base + ["prior_vent"], base + ["prior_vent"] + list(dyn.columns)
    res: Dict[str, object] = {
        "description": "Post hoc: pooled reintubation models scored within groups "
                       "(plan/posthoc-reint-within.md). Aggregate results only.",
        "R2_in_icu": within(d[~d.index.isin(exit_ids)], a2, b2),
        "R3_all": within(d, a2, b2),
    }
    json.dump(res, open(OUT / "posthoc_reint_within.json", "w"), indent=2)
    logger.info(json.dumps(res, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
