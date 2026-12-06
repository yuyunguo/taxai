"""Tests for the light clinician check (synthetic data only)."""

from pathlib import Path

import numpy as np
import pytest

from src.study2.clinician_check_light import (CHOICES, agreement, gwet_ac1, read_workbook,
                                              select_light, write_workbook)


def _key(n_models: int = 7, per: int = 20):
    rows = [{"item_id": f"C-{i + 1:03d}", "model": f"m{i % n_models}", "case_id": f"S2-{i:04d}",
             "judge_score": str((i % 5) - 2)} for i in range(n_models * per)]
    return rows


def test_select_light_first_six_per_model_in_sheet_order():
    chosen = select_light(_key())
    assert len(chosen) == 42
    assert [r["item_id"] for r in chosen] == sorted(r["item_id"] for r in chosen)
    counts = {}
    for r in chosen:
        counts[r["model"]] = counts.get(r["model"], 0) + 1
    assert set(counts.values()) == {6}
    assert chosen[0]["item_id"] == "C-001" and chosen[-1]["item_id"] == "C-042"


def test_select_light_rejects_short_model():
    with pytest.raises(ValueError):
        select_light(_key(per=5))


def test_gwet_ac1_perfect_and_bounds():
    a = np.array([1, 1, 0, -1, 1, 0])
    assert gwet_ac1(a, a) == pytest.approx(1.0)
    assert gwet_ac1(a, -a) < 0.5


def test_workbook_roundtrip(tmp_path: Path):
    from openpyxl import load_workbook

    items = [{"item_id": f"C-{i:03d}", "ai_prediction": "AI estimate 3% (LOW)", "explanation": "x " * 120,
              "score": ""} for i in range(1, 4)]
    p = tmp_path / "sheet.xlsx"
    write_workbook(items, p, "A")
    wb = load_workbook(p)
    ws = wb["Ratings"]
    for r, label in zip(range(6, 9), ("Lower", "Consistent", "Higher")):
        ws.cell(row=r, column=4, value=label)
    wb.save(p)
    assert read_workbook(p) == {"C-001": -1, "C-002": 0, "C-003": 1}
    ws["D7"].value = None
    wb.save(p)
    with pytest.raises(ValueError):
        read_workbook(p)


def test_agreement_rule_and_aggregate_only():
    ids = [f"C-{i:03d}" for i in range(42)]
    judge = {k: (2 if i % 6 else 0) for i, k in enumerate(ids)}
    rater = {k: (1 if i % 6 else 0) for i, k in enumerate(ids)}
    res = agreement(judge, rater, dict(rater), n_boot=200)
    assert res["agreement_judge_vs_A"] == 1.0 and res["validated_for_direction"]
    assert res["majority_higher_supported"]
    assert "S2-" not in str(res)
    with pytest.raises(ValueError):
        agreement(judge, rater, {})
    assert set(CHOICES) == {"Lower", "Consistent", "Higher"}


def test_third_rater_rule():
    """Two raters give the original result; an identical third rater keeps perfect agreement."""
    from src.study2.clinician_check_light import agreement
    ids = [f"I{k:03d}" for k in range(30)]
    rng = np.random.default_rng(0)
    judge = {i: int(v) for i, v in zip(ids, rng.choice([-2, -1, 0, 1, 2], 30))}
    a = {i: int(np.sign(v)) for i, v in judge.items()}
    b = dict(a); b[ids[0]] = -a[ids[0]] if a[ids[0]] else 1
    two = agreement(judge, a, b, n_boot=200)
    assert two["n_raters"] == 2 and "clinician_pairwise_ac1" not in two
    three = agreement(judge, a, b, dict(a), n_boot=200)
    assert three["n_raters"] == 3 and set(three["clinician_pairwise_ac1"]) == {"A-B", "A-C", "B-C"}
    assert three["primary_judge_vs_clinicians_mean_ac1"]["ac1"] >= two["primary_judge_vs_clinicians_mean_ac1"]["ac1"]
    with pytest.raises(ValueError):
        agreement(judge, a, b, {ids[0]: 0})


def test_fourth_rater_rule():
    """Four raters give six clinician pairs; the primary AC1 is the mean over all four."""
    from src.study2.clinician_check_light import agreement, gwet_ac1
    ids = [f"I{k:03d}" for k in range(30)]
    rng = np.random.default_rng(1)
    judge = {i: int(v) for i, v in zip(ids, rng.choice([-2, -1, 0, 1, 2], 30))}
    raters = [{i: int(v) for i, v in zip(ids, rng.choice([-1, 0, 1], 30))} for _ in range(4)]
    four = agreement(judge, *raters, n_boot=200)
    assert four["n_raters"] == 4 and len(four["clinician_pairwise_ac1"]) == 6
    j = np.sign([judge[i] for i in sorted(ids)])
    expect = np.mean([gwet_ac1(j, np.array([r[i] for i in sorted(ids)])) for r in raters])
    assert abs(four["primary_judge_vs_clinicians_mean_ac1"]["ac1"] - round(expect, 3)) < 1e-9
    assert four["agreement_judge_vs_D"] == round(float(np.mean([np.sign(judge[i]) == raters[3][i] for i in ids])), 3)
