"""Generate explanations for one explainer on the cluster (resumable, append-only).

Reads prompts.jsonl ({case_id, condition, prompt}); writes responses/<tag>.jsonl with one record per
(model, condition, case_id). A record, once written, is never regenerated or edited.

Usage (cluster, ollama serve running on OLLAMA_HOST):
    python -m src.study2.runner --prompts bundle/prompts.jsonl --out runs --model gpt-oss:120b --num-ctx 16384
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

from .backends import Backend, OllamaBackend, VLLMBackend

logger = logging.getLogger(__name__)
Key = Tuple[str, str, str]


def model_tag(model: str) -> str:
    """Filesystem-safe model name."""
    return model.replace(":", "_").replace("/", "_").replace(".", "")


def read_jsonl(path: Path) -> Iterator[dict]:
    """Yield records; a truncated final line (killed job) is skipped with a warning."""
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"{path}:{n} unreadable line skipped (truncated write?)")


def done_keys(path: Path) -> Dict[Key, str]:
    """Keys already generated, mapped to the prompt hash they were generated from."""
    if not path.exists():
        return {}
    return {(r["model"], r["condition"], r["case_id"]): r["prompt_sha256"] for r in read_jsonl(path)}


def run(prompts: Path, out_dir: Path, model: str, backend: Backend, options: Dict[str, float],
        conditions: Optional[Tuple[str, ...]] = None, limit: int = 0) -> int:
    """Generate every missing (condition, case) for one model; returns the number of new calls.

    Raises:
        RuntimeError: When a cached record was generated from a different prompt than the current bundle.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = model_tag(model)
    path = out_dir / "responses" / f"{tag}.jsonl"
    path.parent.mkdir(exist_ok=True)
    info_path = out_dir / "model_info" / f"{tag}.json"
    info_path.parent.mkdir(exist_ok=True)
    if not info_path.exists():
        info_path.write_text(json.dumps({"model": model, "options": options, "show": backend.show(model)},
                                        indent=2, default=str))
    done = done_keys(path)
    todo = [r for r in read_jsonl(prompts) if conditions is None or r["condition"] in conditions]
    todo = todo[:limit] if limit else todo
    new = 0
    with open(path, "a") as f:
        for i, r in enumerate(todo, 1):
            key = (model, r["condition"], r["case_id"])
            sha = hashlib.sha256(r["prompt"].encode()).hexdigest()
            if key in done:
                if done[key] != sha:
                    raise RuntimeError(f"{key}: cached response came from a different prompt")
                continue
            out = backend.chat(model, r["prompt"], options)
            f.write(json.dumps({"model": model, "condition": r["condition"], "case_id": r["case_id"],
                                "prompt_sha256": sha, **out}) + "\n")
            f.flush()
            new += 1
            if i % 50 == 0:
                logger.info(f"[{model}] {i}/{len(todo)} ({new} new)")
    logger.info(f"[{model}] done: {len(todo)} prompts, {new} new calls")
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=("ollama", "vllm"), default="ollama")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    options = {"temperature": 0.0, "seed": args.seed, "num_ctx": args.num_ctx}
    if args.backend == "vllm":
        backend = VLLMBackend(os.environ["VLLM_HOST"])
    else:
        backend = OllamaBackend(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    run(args.prompts, args.out, args.model, backend, options,
        tuple(args.conditions) if args.conditions else None, args.limit)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
