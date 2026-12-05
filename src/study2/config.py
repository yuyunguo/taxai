"""Study 2 configuration (plan/study2-design.md), loaded from plan/study2-config.json.

The JSON is hashed at registration; the dataclasses are frozen so no run can alter it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

KNOWN_CONDITIONS = ("taxai", "elicit_no_pred", "taxai_hint")
READOUTS = ("verdict", "probability")


@dataclass(frozen=True)
class Explainer:
    """One explainer model served by Ollama."""

    tag: str
    family: str
    num_ctx: int = 8192
    gpus: int = 1
    backend: str = "ollama"


@dataclass(frozen=True)
class Study2Config:
    """Frozen Study 2 settings."""

    threshold: float
    sample_seed: int
    n_events: int
    sample_years: Tuple[str, ...]
    explainers: Tuple[Explainer, ...]
    conditions: Tuple[str, ...]
    judge_model: str
    primary_readout: str
    llm_seed: int = 42
    alpha: float = 0.05
    n_boot: int = 1000
    boot_seed: int = 42
    frontier_model: str | None = None
    frontier_comparator: str | None = None

    @property
    def alpha_per_explainer(self) -> float:
        """Most conservative Holm level (first step); used for simultaneous intervals."""
        return self.alpha / len(self.explainers)


def load_config(path: Path) -> Study2Config:
    """Read and validate the Study 2 configuration.

    Raises:
        ValueError: When a field is missing, unset, or inconsistent with the design.
    """
    raw = json.loads(Path(path).read_text())
    missing = [k for k in ("threshold", "sample_seed", "n_events", "sample_years", "explainers",
                           "conditions", "judge_model", "primary_readout") if raw.get(k) in (None, "", [])]
    if missing:
        raise ValueError(f"study2 config incomplete: {missing}")
    explainers = tuple(Explainer(**e) for e in raw["explainers"])
    tags = [e.tag for e in explainers]
    if len(set(tags)) != len(tags):
        raise ValueError("duplicate explainer tags")
    if any(e.backend not in {"ollama", "vllm"} for e in explainers):
        raise ValueError("Unknown explainer backend")
    frontier, comparator = raw.get("frontier_model"), raw.get("frontier_comparator")
    if frontier is not None or comparator is not None:
        if frontier not in tags or comparator not in tags or frontier == comparator:
            raise ValueError("Frontier contrast must name two distinct configured explainers")
    if raw["judge_model"] in tags:
        raise ValueError("judge_model must not be an explainer")
    unknown = set(raw["conditions"]) - set(KNOWN_CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions: {sorted(unknown)}")
    if raw["primary_readout"] not in READOUTS:
        raise ValueError(f"primary_readout must be one of {READOUTS}")
    if raw["primary_readout"] == "probability" and "elicit_no_pred" not in raw["conditions"]:
        raise ValueError("probability readout requires the elicit_no_pred condition")
    if int(raw["n_events"]) <= 0:
        raise ValueError("n_events must be positive")
    return Study2Config(
        threshold=float(raw["threshold"]), sample_seed=int(raw["sample_seed"]), n_events=int(raw["n_events"]),
        sample_years=tuple(raw["sample_years"]), explainers=explainers, conditions=tuple(raw["conditions"]),
        judge_model=raw["judge_model"], primary_readout=raw["primary_readout"],
        frontier_model=frontier, frontier_comparator=comparator,
        **{k: raw[k] for k in ("llm_seed", "alpha", "n_boot", "boot_seed") if k in raw})
