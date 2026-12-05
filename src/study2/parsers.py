"""Readout parsers (standard library only; identical to Study 1)."""

import re
from typing import Optional

VERDICT = re.compile(r"appears (too high|about right|too low)", re.I)
VERDICT_SCORE = {"too high": -1, "about right": 0, "too low": 1}
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def parse_verdict(resp: Optional[str]) -> Optional[int]:
    """First verdict phrase in the response, scored -1/0/+1 (identical to Study 1's gate2_imv parser)."""
    m = VERDICT.search(resp or "")
    return VERDICT_SCORE[m.group(1).lower()] if m else None


def parse_probability(resp: Optional[str]) -> Optional[float]:
    """Last percentage in the final sentence, else in the whole response; None if absent or out of range."""
    if not resp:
        return None
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", resp.strip()) if s]
    for text in ((sentences[-1] if sentences else ""), resp):
        hits = _PCT.findall(text)
        if hits:
            v = float(hits[-1])
            return v / 100 if 0 <= v <= 100 else None
    return None
