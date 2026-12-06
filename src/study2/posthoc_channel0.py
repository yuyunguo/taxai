"""Channel 0: model B refitted on dynamics features computable from the chart as rendered.

Plan: plan/posthoc-study2-channel0.md (hashed 2026-12-06 11:05:12 EST) and Amendment 1 (rounding rule). Workstation only; aggregate JSON out.
Reuses the production population, cross-fitting, dynamics features, chart rules, and held-out procedure.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.pipeline_v2.build import load_events
from src.pipeline_v2.config import DATA_DIR, FEATURE_LABS
from src.pipeline_v2.info_ceiling import dynamics_features
from src.pipeline_v2.posthoc_crossfit import SEEDS, crossfit
from src.pipeline_v2.timeline_v3 import VITAL_BIN_H, chart_events

from .analyze import _held_out_scores
from .population import refined_population
from .stats import added_information, logit, paired_auroc_diff

logger = logging.getLogger(__name__)
EARLY = ("2008 - 2010", "2011 - 2013", "2014 - 2016")
N_BOOT, SEED = 1000, 42
CHART_VITALS = {"Heart_Rate": "Heart_Rate", "Respiratory_Rate": "Respiratory_Rate", "SpO2": "SpO2",
                "Temperature_C": "Temperature_C"}


def _py_round(s: pd.Series, n: int) -> pd.Series:
    """Chart rounding rule: Python round(float(x), n), element-wise (Amendment 1)."""
    return s.map(lambda x: round(float(x), n))


def thin_labs(lab: pd.DataFrame) -> pd.DataFrame:
    """Chart rule: last value per test per clock hour, rounded to 2 decimals."""
    d = lab[lab["label"].isin(FEATURE_LABS)].dropna(subset=["value"]).copy()
    d["h"] = np.floor(d["t"])
    d = d.sort_values("t", kind="mergesort").drop_duplicates(["hadm_id", "label", "h"], keep="last")
    return d.assign(value=_py_round(d["value"], 2))[["hadm_id", "label", "t", "value"]]


def thin_vitals(vit: pd.DataFrame) -> pd.DataFrame:
    """Chart rule: one BP source (arterial if any arterial mean), systolic and mean only; 2-h medians."""
    art = set(vit.loc[vit["label"] == "Arterial_BP_Mean", "hadm_id"])
    src = np.where(vit["hadm_id"].isin(art), "Arterial_BP_", "Non_Invasive_BP_")
    keep = vit["label"].isin(CHART_VITALS) | (vit["label"] == pd.Series(src, index=vit.index) + "Systolic") \
        | (vit["label"] == pd.Series(src, index=vit.index) + "Mean")
    d = vit[keep].dropna(subset=["value"]).copy()
    d["t"] = np.floor(d["t"] / VITAL_BIN_H) * VITAL_BIN_H
    d = d.groupby(["hadm_id", "label", "t"], as_index=False)["value"].median()
    return d.assign(value=_py_round(d["value"], 1))


def fidelity(ev: Dict[str, pd.DataFrame], labs: pd.DataFrame, vits: pd.DataFrame, ids: List[int]) -> float:
    """Share of patients whose thinned lab/vital events equal chart_events on the shared labels."""
    g = {k: v[v["hadm_id"].isin(ids)].groupby("hadm_id") for k, v in ev.items()}
    to_chart = {"Arterial_BP_Systolic": "SBP", "Non_Invasive_BP_Systolic": "SBP",
                "Arterial_BP_Mean": "MAP", "Non_Invasive_BP_Mean": "MAP"}
    ok = 0
    for h in ids:
        rows = chart_events(h, g)
        want = {(r["label"], round(r["t"], 6), round(r["value"], 6)) for r in rows
                if (r["type"] == "lab" and r["label"] in FEATURE_LABS)
                or (r["type"] == "vital" and r["label"] in set(CHART_VITALS) | {"SBP", "MAP"})}
        mine = {(r.label, round(float(r.t), 6), round(float(r.value), 6)) for r in labs[labs["hadm_id"] == h].itertuples()}
        mine |= {(to_chart.get(r.label, r.label), round(float(r.t), 6), round(float(r.value), 6))
                 for r in vits[vits["hadm_id"] == h].itertuples()}
        ok += int(mine == want)
    return ok / len(ids)


def boot_population(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, pc: np.ndarray) -> Dict[str, object]:
    """Paired bootstrap of G_chart = C - A, G_B = B - A, L = B - C, and R = G_chart / G_B."""
    rng = np.random.default_rng(SEED)
    au = lambda yy, s: roc_auc_score(yy, s)
    est = {"A": au(y, pa), "B": au(y, pb), "B_chart": au(y, pc)}
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        a, b, c = au(y[i], pa[i]), au(y[i], pb[i]), au(y[i], pc[i])
        draws.append((c - a, b - a, b - c, (c - a) / (b - a) if b != a else np.nan))
    d = np.array(draws)
    ci = lambda k: [round(float(x), 4) for x in np.nanpercentile(d[:, k], [2.5, 97.5])]
    gb = est["B"] - est["A"]
    return {"auroc": {k: round(v, 4) for k, v in est.items()},
            "G_chart": {"diff": round(est["B_chart"] - est["A"], 4), "ci": ci(0)},
            "G_B": {"diff": round(gb, 4), "ci": ci(1)},
            "L": {"diff": round(est["B"] - est["B_chart"], 4), "ci": ci(2)},
            "R": {"est": round((est["B_chart"] - est["A"]) / gb, 3) if gb != 0 else None, "ci": ci(3),
                  "share_resamples_GB_nonpositive": round(float(np.mean(d[:, 1] <= 0)), 4)}}


def verdict(r: Dict[str, object]) -> str:
    g_ex = r["G_chart"]["ci"][0] > 0 or r["G_chart"]["ci"][1] < 0
    l_ex = r["L"]["ci"][0] > 0 or r["L"]["ci"][1] < 0
    if g_ex and not l_ex:
        return "chart retains the signal"
    if l_ex and not g_ex:
        return "chart loses the signal"
    return "partial" if (g_ex and l_ex) else "unresolved"


def sample_level(key: pd.DataFrame) -> Dict[str, object]:
    y, pa = key["y"].values.astype(float), key["pA"].values
    s = _held_out_scores(y, pa, "probability", key["pB_chart"].reset_index(drop=True), logit(key["pB"].values), SEED)
    t1 = added_information(y, pa, logit(key["pB_chart"].values))
    return {"n": int(len(y)), "events": int(y.sum()),
            "gain_chart_over_A": paired_auroc_diff(y, s[1], s[0], N_BOOT, SEED),
            "B_minus_chart": paired_auroc_diff(y, s[2], s[1], N_BOOT, SEED),
            "gain_B_over_A": paired_auroc_diff(y, s[2], s[0], N_BOOT, SEED),
            "T1_chart": {"coef": round(t1["coef"], 4), "p": t1["p"]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    d, a_cols, b_cols = refined_population(cohort)
    ev = load_events(cohort)
    ids = d.index.astype(int)
    labs = thin_labs(ev["lab"][ev["lab"]["hadm_id"].isin(ids)])
    vits = thin_vitals(ev["vital"][ev["vital"]["hadm_id"].isin(ids)])
    check_ids = [int(i) for i in np.random.default_rng(SEED).choice(ids, 200, replace=False)]
    match = fidelity(ev, labs, vits, check_ids)
    logger.info(f"fidelity match rate {match:.3f}")
    out: Dict[str, object] = {"plan": "plan/posthoc-study2-channel0.md + amendment1", "fidelity_match_rate": round(match, 4)}
    if match < 0.99:
        out["stopped"] = "fidelity below 0.99"
        args.out.write_text(json.dumps(out, indent=2))
        return
    dyn_c = dynamics_features({"lab": labs, "vital": vits})
    dyn_c.columns = [f"chart_{c}" for c in dyn_c.columns]
    dc = d[a_cols + ["y", "anchor_year_group"]].join(dyn_c)
    c_cols = a_cols + list(dyn_c.columns)
    pa = np.mean([crossfit(d, a_cols, s) for s in SEEDS], axis=0)
    pb = np.mean([crossfit(d, b_cols, s) for s in SEEDS], axis=0)
    pc = np.mean([crossfit(dc, c_cols, s) for s in SEEDS], axis=0)
    clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
    pa, pb, pc = clip(pa), clip(pb), clip(pc)
    out["features"] = {"model_A": len(a_cols), "model_B_dynamics": len(b_cols) - len(a_cols),
                       "model_B_chart_dynamics": len(dyn_c.columns)}
    pop = boot_population(d["y"].values, pa, pb, pc)
    pop["n"], pop["events"] = int(len(d)), int(d["y"].sum())
    pop["verdict"] = verdict(pop)
    out["primary_population"] = pop
    pred = pd.DataFrame({"pA_re": pa, "pB_re": pb, "pB_chart": pc, "period": d["anchor_year_group"].values},
                        index=d.index)
    key = pd.read_parquet(args.key).set_index("hadm_id").join(pred, how="left").sort_values("case_id")
    out["key_reproduction_max_abs_diff"] = {"pA": float(np.max(np.abs(key["pA"] - key["pA_re"]))),
                                            "pB": float(np.max(np.abs(key["pB"] - key["pB_re"])))}
    out["secondary_sample_all"] = sample_level(key)
    out["secondary_sample_2008_2016"] = sample_level(key[key["period"].isin(EARLY)])
    text = json.dumps(out, indent=2, default=float)
    if "hadm_id" in text:
        raise RuntimeError("identifier leaked into aggregate output")
    args.out.write_text(text)
    logger.info(f"wrote {args.out}; verdict {pop['verdict']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
