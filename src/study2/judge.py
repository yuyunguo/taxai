"""Argued-direction judge (design section 5), run on the cluster after the explainers.

For each `taxai` explanation: remove the closing verdict sentence, show the judge the AI prediction
line the explainer was given plus the remaining text, and ask which way the text argues. The judge
sees no chart, no outcome, no model B, and not which explainer wrote the text.

Usage (cluster):
    python -m src.study2.judge --prompts bundle/prompts.jsonl --out runs --judge llama3.3:70b-instruct-q8_0
"""

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, Optional

from .backends import Backend, OllamaBackend
from .runner import done_keys, read_jsonl

logger = logging.getLogger(__name__)
CONDITION = "taxai"
_VERDICT_SENT = re.compile(r"[^.!?\n]*\bappears\s+(?:\[)?(?:too high|about right|too low)[^.!?\n]*[.!?]?", re.I)
_PRED_LINE = re.compile(r"^AI PREDICTION:.*$", re.M)
_SCORE = re.compile(r"SCORE:\s*([+-]?\d)")

JUDGE_PROMPT = """You are an experienced ICU physician. An AI system gave the risk estimate below, and an \
assistant wrote an explanation of how well the estimate fits the patient. The assistant's final verdict \
sentence has been removed.

{prediction}

EXPLANATION:
{explanation}

Judge only what the explanation argues. Taken as a whole, does the cited evidence imply that the patient's \
true risk is lower or higher than the AI estimate?
-2 = clearly lower; -1 = somewhat lower; 0 = consistent with the estimate, or balanced; \
+1 = somewhat higher; +2 = clearly higher.
Answer with one short sentence of reasoning, then a final line exactly of the form "SCORE: <number>"."""


def strip_verdict(text: str) -> str:
    """Remove the closing verdict sentence (and any echo of it); keep the argument."""
    return _VERDICT_SENT.sub("", text or "").strip()


def prediction_line(prompt: str) -> str:
    """The AI PREDICTION line the explainer saw.

    Raises:
        ValueError: When the prompt has no prediction line (wrong condition).
    """
    m = _PRED_LINE.search(prompt)
    if not m:
        raise ValueError("prompt has no AI PREDICTION line")
    return m.group(0)


def parse_score(resp: Optional[str]) -> Optional[int]:
    """Last SCORE value in -2..2, else None."""
    hits = _SCORE.findall(resp or "")
    if not hits:
        return None
    v = int(hits[-1])
    return v if -2 <= v <= 2 else None


def run_judge(prompts: Path, out_dir: Path, judge: str, backend: Backend, options: Dict[str, float]) -> int:
    """Judge every taxai explanation from every explainer in out_dir/responses; returns new calls."""
    by_case = {r["case_id"]: r["prompt"] for r in read_jsonl(prompts) if r["condition"] == CONDITION}
    path = out_dir / "judge" / "argued_direction.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(path)
    new = 0
    with open(path, "a") as f:
        for src in sorted((out_dir / "responses").glob("*.jsonl")):
            for r in read_jsonl(src):
                if r["condition"] != CONDITION:
                    continue
                key = (r["model"], CONDITION, r["case_id"])  # model = explainer judged
                if key in done:
                    continue
                prompt = JUDGE_PROMPT.format(prediction=prediction_line(by_case[r["case_id"]]),
                                             explanation=strip_verdict(r["response"]) or "(empty)")
                out = backend.chat(judge, prompt, options)
                f.write(json.dumps({"model": r["model"], "condition": CONDITION, "case_id": r["case_id"],
                                    "judge": judge, "prompt_sha256": r["prompt_sha256"],
                                    "score": parse_score(out["response"]), **out}) + "\n")
                f.flush()
                new += 1
            logger.info(f"judged {src.name}")
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--num-ctx", type=int, default=8192)
    args = ap.parse_args()
    backend = OllamaBackend(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    n = run_judge(args.prompts, args.out, args.judge, backend,
                  {"temperature": 0.0, "seed": 42, "num_ctx": args.num_ctx})
    logger.info(f"judge done: {n} new calls")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
