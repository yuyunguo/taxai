"""Draw the Study 2 confirmatory sample and split it into blinded cases and an outcome key.

Workstation only. Writes data_v2/study2/cases_key.parquet (case_id, hadm_id, y, pA, pB, level,
rule_score; never leaves the workstation) and cases_blinded.parquet (case_id, pA, pB, level).

Usage (on the database host):
    PGPASSWORD=... python -m src.study2.sample --config plan/study2-config.json
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Study2Config, load_config

logger = logging.getLogger(__name__)


def draw_sample(pool: pd.DataFrame, n_events: int, seed: int) -> pd.DataFrame:
    """All events up to n_events (random subset if more) and as many non-events, in shuffled order.

    Args:
        pool: index hadm_id; columns y, pA, pB.
        n_events: events wanted.
        seed: sampling seed.

    Returns:
        Sample with a case_id column ("S2-0001", ...) assigned after shuffling, so neither the id nor
        the row order reveals the outcome.

    Raises:
        ValueError: When the pool has fewer non-events than the events drawn.
    """
    rng = np.random.default_rng(seed)
    ev, ne = pool.index[pool["y"] == 1], pool.index[pool["y"] == 0]
    k = min(n_events, len(ev))
    if len(ne) < k:
        raise ValueError(f"only {len(ne)} non-events for {k} events")
    picks = np.concatenate([rng.choice(ev, k, replace=False), rng.choice(ne, k, replace=False)])
    out = pool.loc[rng.permutation(picks)].copy()
    out["case_id"] = [f"S2-{i + 1:04d}" for i in range(len(out))]
    return out


def add_controls(sample: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Label (from pA) and the rebuilt rule control (+1 'too low' if pB > pA, else -1)."""
    return sample.assign(level=np.where(sample["pA"] >= threshold, "HIGH", "LOW"),
                         rule_score=np.where(sample["pB"] > sample["pA"], 1, -1))


def main(cfg: Study2Config, out_dir: Path) -> None:
    from src.pipeline_v2.config import DATA_DIR

    from .population import crossfit_predictions, refined_population

    cohort = pd.read_parquet(DATA_DIR / "cohort.parquet")
    d, a, b = refined_population(cohort)
    pred = crossfit_predictions(d, a, b)
    pool = pred[pred["anchor_year_group"].isin(cfg.sample_years) & (pred["pA"] < cfg.threshold)]
    used = set(pd.read_csv(DATA_DIR / "v4" / "imv_sample.csv")["hadm_id"].astype(int))
    n_seen = int(pool.index.isin(used).sum())
    pool = pool[~pool.index.isin(used)]  # never re-explain a Study 1 case
    logger.info(f"excluded {n_seen} pool cases already explained in Study 1")
    s = add_controls(draw_sample(pool, cfg.n_events, cfg.sample_seed), cfg.threshold)
    out_dir.mkdir(parents=True, exist_ok=True)
    s.rename_axis("hadm_id").reset_index()[["case_id", "hadm_id", "y", "pA", "pB", "level", "rule_score"]] \
        .to_parquet(out_dir / "cases_key.parquet", index=False)
    s[["case_id", "pA", "pB", "level"]].to_parquet(out_dir / "cases_blinded.parquet", index=False)
    meta = {"n_cases": int(len(s)), "events": int(s["y"].sum()), "pool_low_n": int(len(pool)),
            "pool_low_events": int(pool["y"].sum()), "excluded_study1": n_seen, "threshold": cfg.threshold, "seed": cfg.sample_seed}
    (out_dir / "sample_meta.json").write_text(json.dumps(meta, indent=2))
    logger.info(json.dumps(meta))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data_v2/study2"))
    args = ap.parse_args()
    main(load_config(args.config), args.out_dir)
