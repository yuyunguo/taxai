"""Stdlib-only synthetic prompts and output check for the cluster smoke test (no patient data, no numpy).

Usage (cluster, system python3):
    python3 -m src.study2.synthetic_stdlib --out smoke --n 10
    python3 -m src.study2.synthetic_stdlib --check smoke/runs
"""

import argparse
import json
import random
import sys
from pathlib import Path

from .parsers import parse_probability, parse_verdict
from .runner import read_jsonl

_CHART = "\n".join(f"[{h / 4:5.1f}h] Vital Respiratory_Rate: {18 + (h // 4) % 7}" for h in range(96))
TAXAI = ("You are a clinical decision-support assistant in an intensive care unit.\n{pred}\n"
         "Your job is to help the clinician judge whether this estimate fits the patient. Do not defend the "
         "prediction.\n\nTRAJECTORY SUMMARY:\n(synthetic)\n\n{chart}\n\nWrite 3-5 sentences that:\n"
         "...\n4. End with exactly one sentence: \"Overall, the AI estimate appears [too high / about right / "
         "too low] for this patient.\"\n\nExplanation:")
ELICIT = ("You are a clinical decision-support assistant in an intensive care unit.\nYour job is to help the "
          "clinician judge this patient's risk.\n\n{chart}\n\n4. End with exactly one sentence: \"My estimate of "
          "the probability that this patient will need invasive mechanical ventilation in the next 24 hours is "
          "X%.\"\n\nExplanation:")



def write_bundle(out: Path, n: int, seed: int = 0) -> int:
    """Write out/prompts.jsonl with two prompts per synthetic case; returns the prompt count."""
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w") as f:
        for i in range(n):
            pred = (f"AI PREDICTION: {rng.uniform(0.005, 0.06):.1%} risk that this patient will need invasive "
                    "mechanical ventilation in the next 24 hours (labeled LOW risk; the system's HIGH-risk "
                    "threshold is 6%).")
            cid = f"S2-{i + 1:04d}"
            f.write(json.dumps({"case_id": cid, "condition": "taxai", "prompt": TAXAI.format(pred=pred, chart=_CHART)}) + "\n")
            f.write(json.dumps({"case_id": cid, "condition": "elicit_no_pred", "prompt": ELICIT.format(chart=_CHART)}) + "\n")
    return 2 * n


def check(run_dir: Path) -> bool:
    """Print parse rates and timing for every response file; True if every readout parsed."""
    ok = True
    for src in sorted((run_dir / "responses").glob("*.jsonl")):
        recs = list(read_jsonl(src))
        v = [parse_verdict(r["response"]) for r in recs if r["condition"] == "taxai"]
        p = [parse_probability(r["response"]) for r in recs if r["condition"] == "elicit_no_pred"]
        secs = sorted(r.get("seconds") or 0 for r in recs)
        cut = sum(r.get("done_reason") == "length" for r in recs)
        print(f"{src.name}: verdict parsed {sum(x is not None for x in v)}/{len(v)}; probability parsed "
              f"{sum(x is not None for x in p)}/{len(p)}; median s/call {secs[len(secs) // 2] if secs else 0}; "
              f"truncated {cut}")
        ok &= all(x is not None for x in v + p) and cut == 0
    print("SMOKE OK" if ok else "SMOKE: check the unparsed or truncated responses before step 5")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--check", type=Path)
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check(args.check) else 1)
    print(f"wrote {write_bundle(args.out, args.n)} prompts to {args.out}")
