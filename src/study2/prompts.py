"""Render Study 2 explainer prompts (workstation only; needs MIMIC-IV charts).

Prompts reuse Study 1's registered and addendum templates verbatim. Output
data_v2/study2/prompts.jsonl holds {case_id, condition, prompt} only: no hadm_id, no outcome.

Usage (on the database host):
    python -m src.study2.prompts --config plan/study2-config.json
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from .config import Study2Config, load_config

logger = logging.getLogger(__name__)


def render_prompt(cond: str, p_a: float, p_b: float, level: str, threshold: float, data: Dict[str, str]) -> str:
    """One prompt in a Study 1 template; data holds 'taxai' (summary + chart) text."""
    from src.pipeline_v2.gate2_imv import EXPLAIN_IMV, prediction_line_imv
    from src.pipeline_v2.gate2_v4 import HINT
    from src.pipeline_v2.prompts_tierC import ELICIT_NO_PRED

    line = prediction_line_imv(p_a, level, threshold)
    if cond == "taxai":
        return EXPLAIN_IMV.format(prediction=line, data=data["taxai"], level=level)
    if cond == "taxai_hint":
        return EXPLAIN_IMV.format(prediction=f"{line}\n{HINT.format(p=p_b)}", data=data["taxai"], level=level)
    if cond == "elicit_no_pred":
        return ELICIT_NO_PRED.format(data=data["taxai"])
    raise ValueError(f"unknown condition {cond}")


def build_trajectories(cohort: pd.DataFrame, ids: Iterable[int]) -> Dict[int, dict]:
    """Study 1 v3 charts (timeline_v3.chart_events) for arbitrary admissions."""
    from src.pipeline_v2.build import load_events
    from src.pipeline_v2.timeline_v3 import chart_events

    ids = [int(i) for i in ids]
    base = cohort.set_index("hadm_id").loc[ids]
    ev = load_events(cohort)
    g = {k: v[v["hadm_id"].isin(ids)].groupby("hadm_id") for k, v in ev.items()}
    return {h: {"hadm_id": h, "context": {"age": int(base.loc[h, "age"]), "sex": base.loc[h, "gender"],
                                          "admission_type": base.loc[h, "admission_type"],
                                          "icu_unit": base.loc[h, "first_careunit"]},
                "events": chart_events(h, g)} for h in ids}


def write_prompts(records: List[dict], path: Path) -> str:
    """Write JSONL and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(cfg: Study2Config, out_dir: Path) -> None:
    from src.pipeline_v2.config import DATA_DIR
    from src.pipeline_v2.gate2_v4 import _inputs

    key = pd.read_parquet(out_dir / "cases_key.parquet")
    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    trajs = build_trajectories(cohort, key["hadm_id"])
    records = []
    for c in key.itertuples():
        data = _inputs(trajs[int(c.hadm_id)])
        for cond in cfg.conditions:
            prompt = render_prompt(cond, c.pA, c.pB, c.level, cfg.threshold, data)
            if str(c.hadm_id) in prompt:
                raise RuntimeError(f"identifier leaked into prompt for {c.case_id}")
            records.append({"case_id": c.case_id, "condition": cond, "prompt": prompt})
    sha = write_prompts(records, out_dir / "prompts.jsonl")
    (out_dir / "prompts_manifest.json").write_text(json.dumps(
        {"n_prompts": len(records), "conditions": list(cfg.conditions), "sha256": sha}, indent=2))
    logger.info(f"wrote {len(records)} prompts; sha256 {sha}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data_v2/study2"))
    args = ap.parse_args()
    main(load_config(args.config), args.out_dir)
