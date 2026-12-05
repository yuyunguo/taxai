"""Study 2: corrected confirmatory explainer-ceiling audit (plan/study2-design.md).

Workstation modules (need MIMIC data): population, sample, prompts, score, analyze.
Cluster modules (prompts and responses only): backends, runner, judge, synthetic.
"""

from .config import Explainer, Study2Config, load_config

__all__ = ["Explainer", "Study2Config", "load_config"]
