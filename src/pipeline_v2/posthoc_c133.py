"""Post hoc sensitivity analysis excluding patients out of the ICU at the prediction time.

Spec: plan/posthoc-c133-icu-exit.md (hashed before computation). S1-S4 as defined there.
Writes aggregate results only.

Usage (on the database host):
    PGPASSWORD=... python -m src.pipeline_v2.posthoc_c133
"""

import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy import create_engine, text

from .build import load_events
from .config import DATA_DIR, DB
from .gate1_outcomes import outcome_labels
from .gate2_v4 import OUT
from .gate2_v4_analysis import SCORE, boot_auroc, gate2_status, load_cache, verdict
from .info_ceiling import dynamics_features, paired_boot
from .posthoc_v4_gate1 import PROCESS, fit_predict
from .posthoc_v4_gate2 import EXPLAINERS, incremental

logger = logging.getLogger(__name__)


def icu_exit_ids(cohort: pd.DataFrame) -> set:
    """hadm_ids whose index ICU stay ended at or before the prediction time."""
    engine = create_engine(DB.uri)
    with engine.connect() as conn:
        conn.execute(text("CREATE TEMP TABLE cohort (stay_id bigint, pred_time timestamp)"))
        conn.execute(text("INSERT INTO cohort VALUES (:s, :t)"),
                     [{"s": int(s), "t": t.to_pydatetime()} for s, t in zip(cohort["stay_id"], cohort["pred_time"])])
        out = pd.read_sql(text("SELECT c.stay_id FROM cohort c JOIN mimic_icu.icustays i ON i.stay_id = c.stay_id "
                               "WHERE i.outtime <= c.pred_time"), conn)
    return set(cohort.loc[cohort["stay_id"].isin(out["stay_id"]), "hadm_id"].astype(int))


def gate1(d: pd.DataFrame, families: Dict[str, List[str]]) -> Dict[str, object]:
    """Refit A and the comparison models on d; paired test-set gains over A."""
    y = d[d["split"] == "test"]["y"].values
    preds = {k: fit_predict(d, cols) for k, cols in families.items()}
    res: Dict[str, object] = {"n_test": int(len(y)), "events_test": int(y.sum()), "n_total": int(len(d))}
    res["B_auroc"] = paired_boot(y, preds["A"]["test"], preds["B"]["test"], roc_auc_score)
    res["B_auprc"] = paired_boot(y, preds["A"]["test"], preds["B"]["test"], average_precision_score)
    res["ablation_auroc"] = {k: paired_boot(y, preds["A"]["test"], v["test"], roc_auc_score)
                             for k, v in preds.items() if k not in ("A", "B")}
    return res, preds


def gate1_status(r: Dict[str, object]) -> str:
    lo, hi = r["ci95"]
    if r["diff"] >= 0.010 and lo > 0:
        return "open"
    return "closed" if hi < 0.010 else "inconclusive"


def build_frame(cohort: pd.DataFrame, feat: pd.DataFrame, dyn: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    d = feat.join(dyn).loc[lab["hadm_id"]].copy()
    d["y"] = lab["event"].values
    rng = np.random.default_rng(42)
    perm = d[list(dyn.columns)].copy()
    for s in ("train", "val", "test"):
        idx = perm.index[d["split"] == s]
        perm.loc[idx] = perm.loc[idx].values[rng.permutation(len(idx))]
    d[[f"perm__{c}" for c in dyn.columns]] = perm.values
    return d


def gate2(exit_ids: set) -> Dict[str, object]:
    """S3: registered LOW-sample analyses without icu_exit cases."""
    cases = pd.read_csv(OUT / "imv_sample.csv")
    low = cases[(cases["level"] == "LOW") & ~cases["hadm_id"].isin(exit_ids)].copy()
    y, pa, pb, rule = low["y"].values, low["pA"].values, low["pB"].values, low["rule_score"].values
    res: Dict[str, object] = {"n": int(len(low)), "events": int(y.sum()),
                              "n_removed": int(((cases["level"] == "LOW") & cases["hadm_id"].isin(exit_ids)).sum()),
                              "model_A": boot_auroc(y, pa), "model_B": boot_auroc(y, pb),
                              "rule_control": boot_auroc(y, rule), "B_minus_A": boot_auroc(y, pb, pa)}
    for model in EXPLAINERS:
        cache = load_cache(OUT / f"gen_imv_{model.replace(':', '_').replace('.', '')}.jsonl")
        conds = ("static_llm", "taxai", "taxai_hint") if model == "qwen2.5:14b" else ("static_llm", "taxai")
        mr: Dict[str, object] = {}
        scores: Dict[str, np.ndarray] = {}
        for c in conds:
            texts = [cache.get((c, int(h))) for h in low["hadm_id"]]
            if any(t is None for t in texts):
                continue
            v = pd.Series([verdict(t) for t in texts], index=low.index)
            s = v.map(SCORE).fillna(0).values
            scores[c] = s
            a = boot_auroc(y, s)
            mr[c] = {"auroc": a, "h1_status": gate2_status(a), "incremental_firth": incremental(y, pa, v)}
        if "taxai" in scores and "static_llm" in scores:
            mr["taxai_minus_static"] = boot_auroc(y, scores["taxai"], scores["static_llm"])
        res[model] = mr
    return res


def main() -> None:
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    feat = pd.read_parquet(DATA_DIR / "features.parquet").set_index("hadm_id")
    dyn = dynamics_features(load_events(cohort))
    base = [c for c in feat.columns if c not in ("mortality", "split")]
    proc = [c for c in dyn.columns if any(c.endswith(f"_dyn_{p}") for p in PROCESS)]
    value = [c for c in dyn.columns if c not in proc]
    families = {"A": base, "B": base + list(dyn.columns), "A+value": base + value,
                "A+process": base + proc, "A+permuted": base + [f"perm__{c}" for c in dyn.columns]}
    exit_ids = icu_exit_ids(cohort)
    labels = outcome_labels(cohort)
    res: Dict[str, object] = {"description": "Post hoc sensitivity excluding patients whose index ICU stay ended at "
                                             "or before the prediction time (plan/posthoc-c133-icu-exit.md). "
                                             "Aggregate results only.", "n_icu_exit_cohort": len(exit_ids)}

    d = build_frame(cohort, feat, dyn, labels["invasive_ventilation"])
    keep = ~d.index.isin(exit_ids)
    s1, _ = gate1(d[keep], families)
    s1["gate1_status"] = gate1_status(s1["B_auroc"])
    res["S1_vent_gate1_restricted"] = s1
    logger.info(f"S1: {s1}")

    full = {k: fit_predict(d, families[k]) for k in ("A", "B")}
    test = d[d["split"] == "test"]
    m = ~test.index.isin(exit_ids)
    yt = test["y"].values[m]
    s2 = {"n_test": int(m.sum()), "events_test": int(yt.sum()),
          "B_auroc": paired_boot(yt, full["A"]["test"][m], full["B"]["test"][m], roc_auc_score),
          "B_auprc": paired_boot(yt, full["A"]["test"][m], full["B"]["test"][m], average_precision_score),
          "full_test_reference": paired_boot(test["y"].values, full["A"]["test"], full["B"]["test"], roc_auc_score)}
    s2["gate1_status"] = gate1_status(s2["B_auroc"])
    res["S2_vent_gate1_eval_only"] = s2
    logger.info(f"S2: {s2}")

    res["S3_gate2_low"] = gate2(exit_ids)
    logger.info(f"S3: n={res['S3_gate2_low']['n']}")

    dn = build_frame(cohort, feat, dyn, labels["norepinephrine"])
    s4, _ = gate1(dn[~dn.index.isin(exit_ids)], {k: families[k] for k in ("A", "B")})
    s4["gate1_status"] = gate1_status(s4["B_auroc"])
    res["S4_norepi_gate1_restricted"] = s4
    logger.info(f"S4: {s4}")

    json.dump(res, open(OUT / "posthoc_c133.json", "w"), indent=2)
    logger.info(f"wrote {OUT / 'posthoc_c133.json'}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
