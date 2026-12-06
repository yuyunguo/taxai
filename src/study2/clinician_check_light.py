"""Light clinician check of the argued-direction judge (42 items, three choices, one-tab Excel sheet).

Replaces the 140-item, five-point protocol of clinician_check.py before any scoring, to fit the
raters' time (about 30 minutes each). The 42 items are nested in the hashed 140-item draw: the
first six items of each explainer in sheet order. Selection uses the explainer label only, never
the judge score. Everything runs on the workstation; the sheets are MIMIC data.

    draw   write rater workbooks A and B, the private key, and a manifest with SHA-256 hashes
    add-sheet  write one more workbook (e.g. C) from the hashed items; A and B unchanged
    score  read the completed workbooks (A and B, plus C and D when returned) and write aggregate JSON

Usage:
    python -m src.study2.clinician_check_light draw --dir data_v2/study2/clinician_check
    python -m src.study2.clinician_check_light score --dir data_v2/study2/clinician_check \
        --rater-a rating_sheet_A_completed.xlsx --rater-b rating_sheet_B_completed.xlsx \
        --out data_v2/study2/clinician_check/light/agreement.json
"""

import argparse
import csv
import hashlib
import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .clinician_check import SHEET_FIELDS

logger = logging.getLogger(__name__)
PER_MODEL = 6
CATS = (-1, 0, 1)
CHOICES = {"Lower": -1, "Consistent": 0, "Higher": 1}
AC1_FLOOR = 0.40
AC1_MARGIN = 0.15
MAJORITY = 0.50
FONT = "Arial"


def select_light(key_rows: Sequence[Dict], per_model: int = PER_MODEL) -> List[Dict]:
    """First per_model items of each explainer in sheet (item_id) order; keeps sheet order.

    Raises:
        ValueError: if an explainer has fewer than per_model items.
    """
    seen: Dict[str, int] = {}
    out = []
    for r in sorted(key_rows, key=lambda r: r["item_id"]):
        if seen.get(r["model"], 0) < per_model:
            seen[r["model"]] = seen.get(r["model"], 0) + 1
            out.append(r)
    short = [m for m, n in seen.items() if n < per_model]
    if short:
        raise ValueError(f"fewer than {per_model} items for {short}")
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


INTRO = [
    ("Rating sheet {rater}: what does each AI explanation argue?  (42 items, about 30 minutes)", True),
    ("Each row has an AI risk prediction for ventilation in the next 24 hours and an AI-written "
     "explanation (its final verdict removed). For each row, pick in the yellow cell whether the "
     "evidence in the explanation, taken as a whole, points to LOWER risk than the prediction, is "
     "CONSISTENT with it (or balanced), or points to HIGHER risk.", False),
    ("Example (made up): prediction 3%; \"SpO2 fell from 97% to 89% while oxygen needs rose\" -> Higher.  "
     "Please work alone. The text is MIMIC-IV data: do not paste it into any online tool. "
     "Save and return the file the way you received it.", False),
]
HEADER_ROW = 5


def write_workbook(items: Sequence[Dict], path: Path, rater: str) -> None:
    """One-tab workbook: three lines of instructions, then one row per item with a dropdown."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Ratings"
    for col, w in zip("ABCD", (8, 30, 95, 16)):
        ws.column_dimensions[col].width = w
    for i, (text, bold) in enumerate(INTRO, start=1):
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=4)
        c = ws.cell(row=i, column=1, value=text.format(rater=rater))
        c.font = Font(name=FONT, size=12 if bold else 10, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 20 if bold else 42
    thin = Side(style="thin", color="BFBFBF")
    for j, h in enumerate(("Item", "AI prediction", "Explanation", "Your rating"), start=1):
        c = ws.cell(row=HEADER_ROW, column=j, value=h)
        c.font = Font(name=FONT, size=11, bold=True)
        c.fill = PatternFill("solid", start_color="D9E1F2")
    dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES) + '"', allow_blank=True,
                        showErrorMessage=True, error="Please pick Lower, Consistent, or Higher.")
    ws.add_data_validation(dv)
    for i, it in enumerate(items, start=HEADER_ROW + 1):
        for j, v in enumerate((it["item_id"], it["ai_prediction"], it["explanation"], None), start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
        ws.cell(row=i, column=4).fill = PatternFill("solid", start_color="FFFF00")
        dv.add(f"D{i}")
        lines = max(len(str(it["explanation"])) // 100 + 1, len(str(it["ai_prediction"])) // 30 + 1)
        ws.row_dimensions[i].height = 13.5 * lines + 6
    ws.freeze_panes = f"A{HEADER_ROW + 1}"
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.print_title_rows = f"{HEADER_ROW}:{HEADER_ROW}"
    wb.save(path)


def read_workbook(path: Path) -> Dict[str, int]:
    """Completed workbook -> {item_id: -1/0/+1}.

    Raises:
        ValueError: on a blank or unrecognized rating.
    """
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)["Ratings"]
    out = {}
    for row in ws.iter_rows(min_row=HEADER_ROW + 1, values_only=True):
        if row[0] is None:
            continue
        label = str(row[3] or "").strip()
        if label not in CHOICES:
            raise ValueError(f"{path.name} {row[0]}: rating {label!r} is blank or not one of the options")
        out[str(row[0])] = CHOICES[label]
    return out


def gwet_ac1(a: np.ndarray, b: np.ndarray, cats: Sequence[int] = CATS) -> float:
    """Gwet's AC1 for two raters on nominal categories (robust to skewed prevalence)."""
    pa = float((a == b).mean())
    pi = np.array([((a == k).mean() + (b == k).mean()) / 2 for k in cats])
    pe = float((pi * (1 - pi)).sum() / (len(cats) - 1))
    return float("nan") if pe == 1 else (pa - pe) / (1 - pe)


def _boot(stat, n: int, n_boot: int, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, n, n)) for _ in range(n_boot)]
    vals = [v for v in vals if np.isfinite(v)]
    return np.percentile(vals, [2.5, 97.5]).round(3).tolist() if vals else [None, None]


def agreement(judge: Dict[str, int], rater_a: Dict[str, int], rater_b: Dict[str, int],
              rater_c: Optional[Dict[str, int]] = None,
              rater_d: Optional[Dict[str, int]] = None,
              n_boot: int = 2000, seed: int = 42) -> Dict[str, object]:
    """Prespecified light analysis; aggregate output only (item IDs, no case IDs).

    The judge's -2..+2 score is reduced to its direction (-1/0/+1) before comparison. With an
    optional third or fourth rater (rule fixed 2026-12-05, before any scoring), the primary statistic is
    the mean judge-vs-clinician AC1 over all clinicians, the clinician reference is the mean
    pairwise clinician AC1, and the share 'higher' is pooled over all clinicians. With two
    raters the result is identical to the original two-rater rule.

    Raises:
        ValueError: if the score sets do not cover the same items.
    """
    raters = {"A": rater_a, "B": rater_b}
    if rater_c is not None:
        raters["C"] = rater_c
    if rater_d is not None:
        raters["D"] = rater_d
    if any(set(r) != set(judge) for r in raters.values()):
        raise ValueError("judge and rater sheets cover different items")
    ids = sorted(judge)
    j = np.sign(np.array([judge[i] for i in ids]))
    x = {k: np.array([r[i] for i in ids]) for k, r in raters.items()}
    pairs = list(combinations(x, 2))
    n = len(ids)

    def primary(ix: np.ndarray) -> float:
        return float(np.mean([gwet_ac1(j[ix], v[ix]) for v in x.values()]))

    def clinician(ix: np.ndarray) -> float:
        return float(np.mean([gwet_ac1(x[p][ix], x[q][ix]) for p, q in pairs]))

    def pooled_higher(ix: np.ndarray) -> float:
        return float((np.concatenate([v[ix] for v in x.values()]) == 1).mean())

    every = np.arange(n)
    prim = {"ac1": round(primary(every), 3), "ci": _boot(primary, n, n_boot, seed)}
    clin = {"ac1": round(clinician(every), 3), "ci": _boot(clinician, n, n_boot, seed)}
    higher = {"share": round(pooled_higher(every), 3), "ci": _boot(pooled_higher, n, n_boot, seed)}
    confusion = {f"rater_{k}": {str(jv): {str(cv): int(((j == jv) & (v == cv)).sum()) for cv in CATS}
                                for jv in CATS} for k, v in x.items()}
    opposite = [ids[m] for m in range(n) if any(j[m] * v[m] == -1 for v in x.values())]
    validated = bool(prim["ci"][0] is not None and prim["ci"][0] >= AC1_FLOOR
                     and prim["ac1"] >= clin["ac1"] - AC1_MARGIN)
    res: Dict[str, object] = {"n_items": n, "n_raters": len(x),
                              "primary_judge_vs_clinicians_mean_ac1": prim,
                              "clinician_vs_clinician_ac1": clin}
    for k, v in x.items():
        res[f"agreement_judge_vs_{k}"] = round(float((j == v).mean()), 3)
    res["agreement_clinicians"] = round(float(np.mean([(x[p] == x[q]).mean() for p, q in pairs])), 3)
    if len(pairs) > 1:
        res["clinician_pairwise_ac1"] = {f"{p}-{q}": round(gwet_ac1(x[p], x[q]), 3) for p, q in pairs}
    res.update({"judge_share_higher": round(float((j == 1).mean()), 3),
                "clinician_share_higher_pooled": higher,
                "confusion_judge_rows_rater_cols": confusion,
                "items_with_opposite_direction": opposite,
                "rule": f"validated if lower CI of primary AC1 (mean over clinicians) >= {AC1_FLOOR} and "
                        f"primary AC1 >= mean pairwise clinician AC1 - {AC1_MARGIN}; majority-higher claim "
                        f"supported if the lower CI of the pooled clinician share 'higher' > {MAJORITY}",
                "validated_for_direction": validated,
                "majority_higher_supported": bool(higher["ci"][0] is not None and higher["ci"][0] > MAJORITY)})
    return res


def _add_sheet(args: argparse.Namespace) -> None:
    """Write one more rating workbook from the hashed item file; A and B are left untouched."""
    out = args.dir / "light"
    manifest_path = out / "manifest_light.json"
    manifest = json.loads(manifest_path.read_text())
    if _sha256(out / "items_light.csv") != manifest["sha256"]["items_light.csv"]:
        raise ValueError("items_light.csv no longer matches its manifest hash")
    name = f"rating_sheet_{args.rater}.xlsx"
    if (out / name).exists():
        raise FileExistsError(f"{name} already exists")
    with open(out / "items_light.csv", newline="") as f:
        items = list(csv.DictReader(f))
    write_workbook(items, out / name, args.rater)
    manifest["sha256"][name] = _sha256(out / name)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info(f"wrote {name}; sha256 {manifest['sha256'][name]}")


def _draw(args: argparse.Namespace) -> None:
    with open(args.dir / "key_private.csv", newline="") as f:
        key = list(csv.DictReader(f))
    with open(args.dir / "rater_A.csv", newline="") as f:
        text = {r["item_id"]: r for r in csv.DictReader(f)}
    chosen = select_light(key)
    out = args.dir / "light"
    out.mkdir(exist_ok=True)
    items = [{k: text[r["item_id"]][k] for k in SHEET_FIELDS} for r in chosen]
    with open(out / "items_light.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        w.writerows(items)
    with open(out / "key_light_private.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0]))
        w.writeheader()
        w.writerows(chosen)
    for rater in ("A", "B"):
        write_workbook(items, out / f"rating_sheet_{rater}.xlsx", rater)
    names = ["items_light.csv", "key_light_private.csv", "rating_sheet_A.xlsx", "rating_sheet_B.xlsx"]
    hashes = {nm: _sha256(out / nm) for nm in names}
    (out / "manifest_light.json").write_text(json.dumps(
        {"nested_in": "rater_A.csv (sha256 in ../manifest.json)", "per_model": PER_MODEL,
         "n_items": len(items), "rule": "first six items per explainer in sheet order",
         "sha256": hashes}, indent=2))
    logger.info(f"wrote {len(items)} items to {out}; sha256 {json.dumps(hashes)}")


def _score(args: argparse.Namespace) -> None:
    with open(args.dir / "light" / "key_light_private.csv", newline="") as f:
        judge = {r["item_id"]: int(r["judge_score"]) for r in csv.DictReader(f)}
    rater_c = read_workbook(args.rater_c) if args.rater_c else None
    rater_d = read_workbook(args.rater_d) if args.rater_d else None
    res = agreement(judge, read_workbook(args.rater_a), read_workbook(args.rater_b), rater_c, rater_d)
    args.out.write_text(json.dumps(res, indent=2))
    logger.info(f"wrote {args.out}; validated_for_direction={res['validated_for_direction']}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--dir", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--rater-a", type=Path, required=True)
    s.add_argument("--rater-b", type=Path, required=True)
    s.add_argument("--rater-c", type=Path, default=None, help="optional third clinician")
    s.add_argument("--rater-d", type=Path, default=None, help="optional fourth clinician")
    s.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("add-sheet")
    a.add_argument("--dir", type=Path, required=True)
    a.add_argument("--rater", required=True)
    args = ap.parse_args(argv)
    {"draw": _draw, "score": _score, "add-sheet": _add_sheet}[args.cmd](args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
