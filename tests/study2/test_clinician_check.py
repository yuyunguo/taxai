"""Tests for the clinician check (synthetic data only)."""

import csv

import numpy as np
import pytest

from src.study2.clinician_check import (agreement, draw_subset, quadratic_kappa, rater_items, read_sheet,
                                        round_half_away, write_materials)


def _judge_rows(n_models: int = 7, n_cases: int = 30):
    return [{"model": f"m{k}", "case_id": f"S2-{c:04d}", "score": (c % 5) - 2}
            for k in range(n_models) for c in range(n_cases)]


def test_draw_subset_stratified_shuffled_reproducible():
    a, b = draw_subset(_judge_rows()), draw_subset(_judge_rows())
    assert a == b and len(a) == 140
    counts = {}
    for s in a:
        counts[s["model"]] = counts.get(s["model"], 0) + 1
    assert set(counts.values()) == {20}
    assert [s["model"] for s in a[:20]] != ["m0"] * 20  # model not in row order
    assert a[0]["item_id"] == "C-001"
    with pytest.raises(ValueError):
        draw_subset(_judge_rows(n_cases=5))


def test_rater_items_match_judge_inputs_and_hide_identity(tmp_path):
    subset = draw_subset(_judge_rows(2, 25), per_model=3)
    prompts = {f"S2-{c:04d}": f"x\nAI PREDICTION: {c}.0% risk ...\ny" for c in range(25)}
    resp = {(f"m{k}", f"S2-{c:04d}"): "SpO2 fell. Overall, the AI estimate appears too low for this patient."
            for k in range(2) for c in range(25)}
    items = rater_items(subset, prompts, resp)
    assert items[0]["explanation"] == "SpO2 fell." and items[0]["ai_prediction"].startswith("AI PREDICTION")
    write_materials(subset, items, tmp_path)
    header = (tmp_path / "rater_A.csv").read_text().splitlines()[0]
    assert header == "item_id,ai_prediction,explanation,score"
    assert "S2-" not in (tmp_path / "rater_A.csv").read_text().split("AI PREDICTION")[0]
    assert "m0" not in (tmp_path / "rater_B.csv").read_text()


def test_kappa_and_rounding():
    assert quadratic_kappa([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2]) == pytest.approx(1.0)
    assert np.isnan(quadratic_kappa([0, 0, 0], [0, 0, 0]))
    assert [round_half_away(v) for v in (0.5, -0.5, 1.5, -1.5, 0.0)] == [1, -1, 2, -2, 0]


def test_agreement_rule_and_sheet_validation(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"C-{i:03d}" for i in range(1, 141)]
    truth = rng.integers(-2, 3, 140)
    judge = {i: int(t) for i, t in zip(ids, truth)}
    near = lambda: {i: int(np.clip(t + rng.integers(-1, 2) * (rng.uniform() < 0.2), -2, 2))  # noqa: E731
                    for i, t in zip(ids, truth)}
    res = agreement(judge, near(), near(), n_boot=200)
    assert res["validated_for_direction"] and res["n_items"] == 140
    noise = {i: int(v) for i, v in zip(ids, rng.integers(-2, 3, 140))}
    assert not agreement(noise, near(), near(), n_boot=200)["validated_for_direction"]
    p = tmp_path / "s.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "ai_prediction", "explanation", "score"])
        w.writerow(["C-001", "x", "y", "+3"])
    with pytest.raises(ValueError, match="outside"):
        read_sheet(p)
