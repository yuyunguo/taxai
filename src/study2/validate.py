"""Verify final response and judge coverage before analysis."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from .config import Study2Config
from .parsers import parse_probability, parse_verdict
from .runner import model_tag, read_jsonl


def _check_records(path: Path, expected: dict, judge: str | None = None) -> dict:
    seen = set()
    quality = Counter({"truncated": 0, "empty": 0, "provider_flagged_refusal": 0, "unparsed": 0})
    for row in read_jsonl(path):
        key = (row["model"], row["condition"], row["case_id"])
        if key in seen:
            raise ValueError(f"{path.name}: duplicate result {key}")
        if key not in expected or expected[key] != row["prompt_sha256"]:
            raise ValueError(f"{path.name}: unexpected result or prompt hash mismatch for {key}")
        if judge is not None and row.get("judge") != judge:
            raise ValueError(f"{path.name}: unexpected judge for {key}")
        seen.add(key)
        quality["truncated"] += row.get("done_reason") == "length"
        response = row.get("response") or ""
        quality["empty"] += not response.strip()
        quality["provider_flagged_refusal"] += bool(row.get("refusal") or row.get("done_reason") == "content_filter")
        if judge is not None:
            quality["unparsed"] += row.get("score") is None
        elif row["condition"] in {"elicit_no_pred", "elicit_with_pred_matched"}:
            quality["unparsed"] += parse_probability(response) is None
        else:
            quality["unparsed"] += parse_verdict(response) is None
    if seen != expected.keys():
        raise ValueError(f"{path.name}: missing {len(expected.keys() - seen)} expected results")
    return dict(quality)


def validate_run(cfg: Study2Config, prompts: Path, runs: Path,
                 case_ids: set[str] | None = None) -> dict:
    """Require exact key and hash coverage for the configured explainers and judge."""
    hashes = {}
    cases = set()
    for row in read_jsonl(prompts):
        key = (row["condition"], row["case_id"])
        if key in hashes:
            raise ValueError(f"Duplicate prompt key {key}")
        hashes[key] = sha256(row["prompt"].encode()).hexdigest()
        cases.add(row["case_id"])
    if not cases or hashes.keys() != {(c, case) for c in cfg.conditions for case in cases}:
        raise ValueError("Prompts do not cover every configured condition and case")
    if case_ids is not None and cases != case_ids:
        raise ValueError("Prompt cases differ from the outcome key")

    responses = runs / "responses"
    expected_files = {responses / f"{model_tag(e.tag)}.jsonl" for e in cfg.explainers}
    if set(responses.glob("*.jsonl")) != expected_files:
        raise ValueError("Response files differ from the configured explainer panel")
    quality = {}
    judged = {}
    for explainer in cfg.explainers:
        tag = explainer.tag
        expected = {(tag, *key): digest for key, digest in hashes.items()}
        quality[tag] = _check_records(responses / f"{model_tag(tag)}.jsonl", expected)
        judged.update({key: digest for key, digest in expected.items() if key[1] == "taxai"})
    judge_quality = _check_records(runs / "judge" / "argued_direction.jsonl", judged, cfg.judge_model)
    return {"explainers": quality, "judge": judge_quality}


def validate_matched_run(model: str, prompts: Path, runs: Path, cases: set[str]) -> dict:
    """Check the separately stored prediction-display substudy responses."""
    condition = "elicit_with_pred_matched"
    expected = {}
    for row in read_jsonl(prompts):
        key = (model, row["condition"], row["case_id"])
        if key in expected:
            raise ValueError(f"Duplicate matched prompt key {key}")
        expected[key] = sha256(row["prompt"].encode()).hexdigest()
    if expected.keys() != {(model, condition, case) for case in cases}:
        raise ValueError("Matched prompts do not cover the outcome key exactly")
    return _check_records(runs / "responses" / f"{model_tag(model)}.jsonl", expected)
