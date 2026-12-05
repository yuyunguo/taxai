"""Turn raw responses into per-case readouts (no outcome needed; runs anywhere).

Output frame: one row per (explainer, case_id) with verdict (-1/0/+1 or NaN), probability (0-1 or NaN),
argued (-2..2 or NaN), plus missing flags. Parsers match Study 1 exactly.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .parsers import parse_probability, parse_verdict
from .runner import read_jsonl

def readouts(run_dir: Path) -> pd.DataFrame:
    """Collect all explainer and judge outputs under run_dir into one tidy frame."""
    rows = []
    for src in sorted((run_dir / "responses").glob("*.jsonl")):
        for r in read_jsonl(src):
            if r["condition"] == "taxai":
                rows.append({"explainer": r["model"], "case_id": r["case_id"],
                             "verdict": parse_verdict(r["response"])})
            elif r["condition"] == "elicit_no_pred":
                rows.append({"explainer": r["model"], "case_id": r["case_id"],
                             "probability": parse_probability(r["response"])})
    judge = run_dir / "judge" / "argued_direction.jsonl"
    if judge.exists():
        rows += [{"explainer": r["model"], "case_id": r["case_id"], "argued": r["score"]}
                 for r in read_jsonl(judge)]
    if not rows:
        raise FileNotFoundError(f"no responses under {run_dir}")
    df = pd.DataFrame(rows).groupby(["explainer", "case_id"], as_index=False).first()
    for col in ("verdict", "probability", "argued"):
        if col not in df:
            df[col] = np.nan
    return df[["explainer", "case_id", "verdict", "probability", "argued"]]
