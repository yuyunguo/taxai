"""Tests for src/study2 that need no patient data (run anywhere, including the cluster)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.study2.analyze import analyze, classify
from src.study2.backends import FakeBackend
from src.study2.config import load_config
from src.study2.judge import parse_score, prediction_line, run_judge, strip_verdict
from src.study2.runner import done_keys, run
from src.study2.sample import add_controls, draw_sample
from src.study2.score import parse_probability, parse_verdict, readouts
from src.study2.stats import added_information, holm
from src.study2.synthetic import make_bundle
from src.study2.validate import validate_run

ROOT = Path(__file__).resolve().parents[2]
OPTS = {"temperature": 0.0, "seed": 42, "num_ctx": 8192}


def _cfg(tmp_path: Path, **over) -> Path:
    raw = json.loads((ROOT / "plan" / "study2-config.json").read_text())
    if "explainers" in over:
        raw.pop("frontier_model", None)
        raw.pop("frontier_comparator", None)
    raw.update(over)
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(raw))
    return p


def test_config_loads_and_validates(tmp_path):
    cfg = load_config(ROOT / "plan" / "study2-config.json")
    assert cfg.primary_readout == "probability" and len(cfg.explainers) == 7
    with pytest.raises(ValueError, match="judge_model"):
        load_config(_cfg(tmp_path, judge_model="gpt-oss:120b"))
    with pytest.raises(ValueError, match="requires the elicit_no_pred"):
        load_config(_cfg(tmp_path, conditions=["taxai"]))
    with pytest.raises(ValueError, match="incomplete"):
        load_config(_cfg(tmp_path, n_events=None))


def test_draw_sample_balanced_shuffled_and_reproducible():
    pool = pd.DataFrame({"y": [1] * 30 + [0] * 300, "pA": 0.03, "pB": 0.04}, index=range(1000, 1330))
    a, b = draw_sample(pool, 1000, 7), draw_sample(pool, 1000, 7)
    assert len(a) == 60 and a["y"].sum() == 30
    assert a.index.tolist() == b.index.tolist()
    assert a["y"].iloc[:30].sum() not in (0, 30)  # outcome not in row order
    assert a["case_id"].iloc[0] == "S2-0001"
    s = add_controls(a, 0.0647)
    assert set(s["level"]) == {"LOW"} and set(s["rule_score"]) == {1}


def test_draw_sample_fails_without_enough_non_events():
    pool = pd.DataFrame({"y": [1] * 5 + [0] * 2, "pA": 0.03, "pB": 0.04})
    with pytest.raises(ValueError, match="non-events"):
        draw_sample(pool, 5, 0)


def test_parsers():
    assert parse_verdict("x. Overall, the AI estimate appears too low for this patient.") == 1
    assert parse_verdict("appears [too high / about right / too low]") is None
    assert parse_verdict(None) is None
    assert parse_probability("Mixed. My estimate ... is 12.5%.") == pytest.approx(0.125)
    assert parse_probability("No number here.") is None
    assert parse_score("reason\nSCORE: -2") == -2 and parse_score("SCORE: 7") is None


def test_strip_verdict_and_prediction_line():
    text = "SpO2 fell to 88% at 20 h. Overall, the AI estimate appears too low for this patient."
    assert strip_verdict(text) == "SpO2 fell to 88% at 20 h."
    assert prediction_line("a\nAI PREDICTION: 3.0% risk ...\nb") == "AI PREDICTION: 3.0% risk ..."
    with pytest.raises(ValueError):
        prediction_line("no line")


def test_runner_resumes_and_refuses_changed_prompts(tmp_path):
    make_bundle(tmp_path / "b", 6)
    prompts = tmp_path / "b" / "prompts.jsonl"
    assert run(prompts, tmp_path / "r", "m:1", FakeBackend(), OPTS) == 12
    assert run(prompts, tmp_path / "r", "m:1", FakeBackend(), OPTS) == 0
    assert len(done_keys(tmp_path / "r" / "responses" / "m_1.jsonl")) == 12
    lines = prompts.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["prompt"] += " changed"
    prompts.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    with pytest.raises(RuntimeError, match="different prompt"):
        run(prompts, tmp_path / "r", "m:1", FakeBackend(), OPTS)


def test_runner_skips_truncated_last_line(tmp_path):
    make_bundle(tmp_path / "b", 3)
    run(tmp_path / "b" / "prompts.jsonl", tmp_path / "r", "m:1", FakeBackend(), OPTS, limit=2)
    with open(tmp_path / "r" / "responses" / "m_1.jsonl", "a") as f:
        f.write('{"model": "m:1", "cond')
    assert run(tmp_path / "b" / "prompts.jsonl", tmp_path / "r", "m:1", FakeBackend(), OPTS) == 4


def test_added_information_detects_signal_and_ignores_constants():
    rng = np.random.default_rng(0)
    n = 2000
    p_a = rng.uniform(0.01, 0.1, n)
    x = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(np.log(p_a / (1 - p_a)) + 0.8 * x)))).astype(float)
    assert added_information(y, p_a, x)["p"] < 1e-6
    assert added_information(y, p_a, np.zeros(n))["p"] == 1.0
    assert added_information(y, p_a, rng.normal(size=n))["p"] > 0.001


def test_added_information_is_invariant_to_readout_units():
    rng = np.random.default_rng(42)
    p_a = rng.uniform(0.01, 0.06, 776)
    y = rng.binomial(1, 0.5, len(p_a))
    readout = rng.normal(size=len(p_a))
    original = added_information(y, p_a, readout)
    rescaled = added_information(y, p_a, 10 * readout + 3)

    assert rescaled["lr"] == pytest.approx(original["lr"])
    assert rescaled["p"] == pytest.approx(original["p"])
    np.testing.assert_allclose(rescaled["lp_base"], original["lp_base"])
    np.testing.assert_allclose(rescaled["lp_full"], original["lp_full"])


def test_holm_and_classify():
    assert holm([0.001, 0.02, 0.04], 0.05) == [True, True, True]
    assert holm([0.001, 0.03, 0.04], 0.05) == [True, False, False]
    assert classify(True, True, False) == "transmits"
    assert classify(False, True, True) == "fails to transmit"
    assert classify(False, True, False) == "indeterminate"


def test_end_to_end_synthetic(tmp_path):
    key = make_bundle(tmp_path / "b", 120, seed=3)
    prompts = tmp_path / "b" / "prompts.jsonl"
    cfg = load_config(_cfg(tmp_path, explainers=[{"tag": "a:1", "family": "x"}, {"tag": "b:1", "family": "y"}],
                           judge_model="j:1", n_boot=50))
    for e in cfg.explainers:
        run(prompts, tmp_path / "r", e.tag, FakeBackend(), OPTS)
    assert run_judge(prompts, tmp_path / "r", "j:1", FakeBackend(), OPTS) == 240
    reads = readouts(tmp_path / "r")
    assert len(reads) == 240 and reads["verdict"].notna().all() and reads["argued"].notna().all()
    res = analyze(cfg, key, reads)
    assert res["n_cases"] == 120
    assert set(res["explainers"]["a:1"]) == {"probability", "verdict", "argued"}
    assert res["explainers"]["a:1"]["probability"]["class"] in {"transmits", "fails to transmit", "indeterminate"}
    improvement = res["explainers"]["a:1"]["probability"]["oof_auroc_gain_over_model_A"]
    assert -1 <= improvement["diff"] <= 1
    assert len(improvement["ci"]) == 2
    assert "hadm_id" not in json.dumps(res, default=float)


def test_held_out_shortfall_is_zero_when_probability_matches_control(tmp_path):
    key = make_bundle(tmp_path / "bundle", 120, seed=3)
    cfg = load_config(_cfg(tmp_path, explainers=[{"tag": "a:1", "family": "x"}],
                           judge_model="j:1", n_boot=20))
    reads = pd.DataFrame({"case_id": key["case_id"], "explainer": "a:1",
                          "probability": key["pB"], "verdict": np.nan, "argued": np.nan})
    result = analyze(cfg, key, reads)["explainers"]["a:1"]["probability"]
    assert result["shortfall_vs_control"] == {"diff": 0.0, "ci": [0.0, 0.0]}
    assert result["oof_nonlinear_model_A"]["shortfall_vs_control"] == {"diff": 0.0, "ci": [0.0, 0.0]}
    assert len(result["oof_nonlinear_model_A"]["gain_over_model_A"]["ci"]) == 2


@pytest.mark.parametrize("damage", ["duplicate", "missing", "hash", "judge_missing"])
def test_run_validation_rejects_incomplete_or_mismatched_outputs(tmp_path, damage):
    make_bundle(tmp_path / "b", 6)
    prompts = tmp_path / "b" / "prompts.jsonl"
    runs = tmp_path / "runs"
    cfg = load_config(_cfg(tmp_path, explainers=[{"tag": "a:1", "family": "x"}], judge_model="j:1"))
    run(prompts, runs, "a:1", FakeBackend(), OPTS)
    run_judge(prompts, runs, "j:1", FakeBackend(), OPTS)
    validate_run(cfg, prompts, runs)

    path = runs / "responses" / "a_1.jsonl"
    if damage == "judge_missing":
        path = runs / "judge" / "argued_direction.jsonl"
    lines = path.read_text().splitlines()
    if damage == "duplicate":
        lines[-1] = lines[0]
    elif damage == "hash":
        row = json.loads(lines[-1])
        row["prompt_sha256"] = "wrong"
        lines[-1] = json.dumps(row)
    else:
        lines.pop()
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        validate_run(cfg, prompts, runs)


def test_matched_probability_prompt_only_adds_prediction_line(tmp_path):
    from src.study2.matched_prompts import write_matched_prompts

    make_bundle(tmp_path / "b", 6)
    source = tmp_path / "b" / "prompts.jsonl"
    output = tmp_path / "matched.jsonl"
    write_matched_prompts(source, output)
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    shown = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(shown) == 6
    for matched in shown:
        case = {row["condition"]: row["prompt"] for row in rows if row["case_id"] == matched["case_id"]}
        assert matched["condition"] == "elicit_with_pred_matched"
        line, remainder = matched["prompt"].split("\n", 1)
        assert line == prediction_line(case["taxai"])
        assert remainder == case["elicit_no_pred"]


def test_paired_probability_contrasts_share_the_same_scores(tmp_path):
    key = make_bundle(tmp_path / "bundle", 120, seed=3)
    cfg = load_config(_cfg(tmp_path, explainers=[{"tag": "a:1", "family": "x"}, {"tag": "b:1", "family": "y"}],
                           frontier_model="a:1", frontier_comparator="b:1", judge_model="j:1", n_boot=20))
    one = pd.DataFrame({"case_id": key["case_id"], "explainer": "a:1",
                        "probability": key["pB"], "verdict": np.nan, "argued": np.nan})
    reads = pd.concat([one, one.assign(explainer="b:1")])
    matched = one.set_index("case_id")["probability"]
    contrasts = analyze(cfg, key, reads, matched)["probability_contrasts"]
    for name in ("frontier_minus_comparator", "shown_minus_hidden", "shown_minus_hidden_complete_pairs"):
        assert contrasts[name] == {"diff": 0.0, "ci": [0.0, 0.0]}
    assert contrasts["matched_complete_pairs"] == 120


def test_vllm_backend_preserves_smoke_settings_without_regeneration(tmp_path, monkeypatch):
    from src.study2.backends import VLLMBackend

    backend = VLLMBackend("http://localhost")
    calls = []

    def post(path, body):
        calls.append(body)
        assert path == "/v1/chat/completions"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 512 and body["seed"] == 42
        return {"choices": [{"message": {"content": "5%"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(backend, "_post", post)
    monkeypatch.setattr(backend, "show", lambda model: {"id": model})
    make_bundle(tmp_path / "bundle", 6)
    prompts = tmp_path / "bundle" / "prompts.jsonl"
    runs = tmp_path / "runs"
    assert run(prompts, runs, "qwen:frontier", backend, OPTS) == 12
    assert run(prompts, runs, "qwen:frontier", backend, OPTS) == 0
    assert len(calls) == 12


def test_cluster_path_is_stdlib_only(tmp_path):
    """The GPU-job modules must import with the standard library alone (the cluster system python3)."""
    import subprocess
    import sys
    code = ("import sys, importlib.abc\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path, target=None):\n"
            "        if name.split('.')[0] in {'numpy', 'pandas', 'scipy', 'sklearn', 'pyarrow'}:\n"
            "            raise ImportError(f'non-stdlib import: {name}')\n"
            "sys.meta_path.insert(0, Block())\n"
            "import src.study2.runner, src.study2.judge, src.study2.synthetic_stdlib, src.study2.config\n"
            f"from src.study2.synthetic_stdlib import write_bundle, check\n"
            f"from pathlib import Path\n"
            f"from src.study2.runner import run\n"
            f"from src.study2.backends import FakeBackend\n"
            f"p = Path(r'{tmp_path}')\n"
            "write_bundle(p / 'b', 3)\n"
            "run(p / 'b' / 'prompts.jsonl', p / 'r', 'm:1', FakeBackend(), {})\n"
            "assert check(p / 'r')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
