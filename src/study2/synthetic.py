"""Synthetic bundle for the cluster smoke test and the end-to-end test (no patient data).

Writes prompts.jsonl in the real format (same instruction text shape and roughly the real length)
and a matching synthetic outcome key, so the whole chain runner -> judge -> score -> analyze can be
exercised before real data is shipped.

Usage:
    python -m src.study2.synthetic --out smoke --n 20
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .prompts import write_prompts
from .synthetic_stdlib import _CHART, ELICIT, TAXAI

logger = logging.getLogger(__name__)


def make_bundle(out: Path, n: int, seed: int = 0) -> pd.DataFrame:
    """Write out/prompts.jsonl and out/cases_key.parquet for n synthetic cases; returns the key."""
    rng = np.random.default_rng(seed)
    p_a = rng.uniform(0.005, 0.06, n)
    p_b = np.clip(p_a * rng.lognormal(0, 0.4, n), 1e-4, 0.5)
    y = (rng.uniform(size=n) < np.clip(3 * p_b, 0, 1)).astype(int)
    y[:2] = [1, 0]  # both classes present
    key = pd.DataFrame({"case_id": [f"S2-{i + 1:04d}" for i in range(n)], "hadm_id": -np.arange(1, n + 1),
                        "y": y, "pA": p_a, "pB": p_b, "level": "LOW",
                        "rule_score": np.where(p_b > p_a, 1, -1)})
    recs = []
    for c in key.itertuples():
        pred = (f"AI PREDICTION: {c.pA:.1%} risk that this patient will need invasive mechanical ventilation in "
                f"the next 24 hours (labeled LOW risk; the system's HIGH-risk threshold is 6%).")
        recs.append({"case_id": c.case_id, "condition": "taxai", "prompt": TAXAI.format(pred=pred, chart=_CHART)})
        recs.append({"case_id": c.case_id, "condition": "elicit_no_pred", "prompt": ELICIT.format(chart=_CHART)})
    out.mkdir(parents=True, exist_ok=True)
    write_prompts(recs, out / "prompts.jsonl")
    key.to_parquet(out / "cases_key.parquet", index=False)
    return key


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    make_bundle(args.out, args.n)
    logger.info(f"synthetic bundle in {args.out}")
