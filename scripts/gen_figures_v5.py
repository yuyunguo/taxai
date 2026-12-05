"""Figures for manuscript v5 (Study 2 leads; three-agent audit).

Figure 1: a, the three agents and four channels; b, information-access matrix.
Figure 2: channel evidence from Study 2 (aggregate JSON only):
    a, held-out AUROC gain over Model A: the analyzer (Model B) and each explainer's probability;
    b, paired contrasts (frontier minus 72B; prediction shown minus hidden);
    c, AUROC of the three readouts per explainer, with the rule control.
Figure 3: Study 2 readout distributions per explainer (verdict; argued direction).

Inputs: results_v2/study2/study2_results.json, results_v2/study2/analyzer_gain.json.

Usage:
    python scripts/gen_figures_v5.py
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

logger = logging.getLogger(__name__)
RES = Path("results_v2/study2")
OUT = Path("figures_v2")
RED, GREY, BLUE, GREEN, ORANGE = "#C0392B", "#9E9E9E", "#4C8CBF", "#5BAE6E", "#E08E2B"
EXPLAINERS: Tuple[Tuple[str, str], ...] = (
    ("qwen2.5:14b", "Qwen2.5 14B"), ("qwen2.5:32b", "Qwen2.5 32B"),
    ("qwen2.5:72b-instruct-q8_0", "Qwen2.5 72B (8-bit)"), ("gemma3:27b", "Gemma 3 27B"),
    ("gpt-oss:20b", "gpt-oss 20B"), ("gpt-oss:120b", "gpt-oss 120B"),
    ("Qwen/Qwen3.5-122B-A10B-FP8", "Qwen3.5 122B-A10B"),
)
PRACTICAL_REF = 0.010


def _load() -> Tuple[Dict, Dict]:
    return (json.loads((RES / "study2_results.json").read_text()),
            json.loads((RES / "analyzer_gain.json").read_text()))


def figure1() -> None:
    fig = plt.figure(figsize=(7.2, 4.6), dpi=300)
    ax = fig.add_axes([0, 0.42, 1, 0.58])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "black",
            fs: float = 7.0, weight: str = "normal") -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", dy: float = 0.12) -> None:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="black"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="bottom", fontsize=6.3,
                    color=RED, weight="bold")

    ax.text(0.05, 3.08, "a", fontsize=9, weight="bold")
    box(0.1, 1.55, 1.55, 1.0, "Patient record\n(24 h after\nICU admission)", "#F2F2F2", fs=6.8, weight="bold")
    box(2.35, 1.55, 2.0, 1.0, "Analyzer agent\nstatistical risk model\n(model A; model B adds\ntrajectory dynamics)",
        "#FBE9E7", ec=RED, fs=6.4)
    box(5.15, 1.55, 2.0, 1.0, "Explainer agent\nlanguage model under audit\n(seven models,\n14B to 122B)",
        "#E8F1F8", ec=BLUE, fs=6.4)
    box(7.95, 1.55, 1.95, 1.0, "Judge agent\nseparate language model\n(argued direction,\n−2 to +2)",
        "#EAF5EC", ec=GREEN, fs=6.4)
    box(4.1, 0.1, 2.3, 0.6, "Outcome: invasive ventilation\nwithin 24 h (never shown)", "white", ec=GREY, fs=6.2)
    arrow(1.65, 2.05, 2.35, 2.05)
    arrow(4.35, 2.05, 5.15, 2.05)
    arrow(7.15, 2.05, 7.95, 2.05)
    lab = dict(fontsize=7.0, color=RED, weight="bold", ha="center", va="center",
               bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=RED, lw=0.6))
    ax.text(4.75, 2.32, "2", **lab)
    ax.text(7.55, 2.32, "4", **lab)
    ax.add_patch(FancyArrowPatch((1.0, 2.55), (6.15, 2.55), connectionstyle="arc3,rad=-0.25",
                                 arrowstyle="-|>", mutation_scale=9, lw=0.8, color=GREY, ls="--"))
    ax.text(3.6, 3.0, "chart", fontsize=6.2, color=GREY, ha="center")
    for x1, x2, n in ((3.35, 4.55, "1"), (6.15, 5.95, "3"), (8.9, 6.4, None)):
        ax.add_patch(FancyArrowPatch((x1, 1.55), (x2, 0.7 if n else 0.5), arrowstyle="-|>", mutation_scale=8,
                                     lw=0.8, color=GREY, ls="--"))
        if n:
            ax.text((x1 + x2) / 2 - 0.25, 1.12, n, **lab)
    ax.text(9.05, 0.5, "outputs scored\nagainst the outcome", fontsize=5.8, color=GREY, ha="center")
    ax.text(0.1, 0.95, "Channels tested\n(1) analyzer → outcome\n(2) analyzer → explainer\n"
            "(3) explainer → outcome\n(4) explainer → judge", fontsize=6.0, va="center")

    bx = fig.add_axes([0.06, 0.02, 0.9, 0.36])
    bx.axis("off")
    bx.text(-0.06, 1.02, "b", fontsize=9, weight="bold", transform=bx.transAxes)
    cols = ["Patient chart", "Analyzer's\nprediction", "Outcome", "Model B", "Other agents'\noutputs"]
    rows = [("Analyzer (model A/B)", ["features", "produces it", "training folds", "fits it", "none"]),
            ("Explainer", ["full", "shown or hidden\n(by design)", "never", "never", "none"]),
            ("Judge", ["none", "shown", "never", "never", "explanation,\nverdict removed"])]
    colors = {"never": "#F6D5D1", "none": "#F2F2F2"}
    table = bx.table(cellText=[r[1] for r in rows], rowLabels=[r[0] for r in rows], colLabels=cols,
                     loc="center", cellLoc="center", rowLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(6.4)
    table.scale(1, 2.1)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0.5)
        if i > 0 and j >= 0:
            cell.set_facecolor(colors.get(cell.get_text().get_text(), "white"))
        if i == 0:
            cell.set_text_props(weight="bold")
    fig.savefig(OUT / "fig1_three_agents.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def _ci_row(d: Dict) -> Tuple[float, float, float]:
    return d["diff"], d["ci"][0], d["ci"][1]


def figure2() -> None:
    res, ag = _load()
    ex = res["explainers"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 3.4), dpi=300,
                                  gridspec_kw={"width_ratios": [1.45, 0.85, 1.25]})
    rows: List[Tuple[str, float, float, float, str]] = [
        ("Analyzer: model B", *_ci_row(ag["linear"]["gain_B_over_A"]), RED)]
    rows += [(lab, *_ci_row(ex[tag]["probability"]["oof_auroc_gain_over_model_A"]), BLUE) for tag, lab in EXPLAINERS]
    ys = list(range(len(rows)))[::-1]
    for y, (lab, d, lo, hi, col) in zip(ys, rows):
        a.plot([lo, hi], [y, y], color=col, lw=1.4)
        a.plot(d, y, "o", color=col, ms=4)
    a.axvline(0, color="black", lw=0.6)
    a.axvline(PRACTICAL_REF, color=GREY, lw=0.8, ls="--")
    a.text(PRACTICAL_REF + 0.0005, -0.55, "+0.010 reference", fontsize=5.6, color=GREY, ha="left", va="center")
    a.set_yticks(ys)
    a.set_yticklabels([r[0] for r in rows], fontsize=6.3)
    a.set_xlabel("Held-out AUROC gain over model A", fontsize=6.8)
    a.set_title("a  Information beyond the prediction\n(channels 1 and 3)", fontsize=7, loc="left")
    a.tick_params(axis="x", labelsize=6.2)
    a.set_ylim(-0.8, len(rows) - 0.4)

    pc = res["probability_contrasts"]
    crow = [("Qwen3.5 122B minus\nQwen2.5 72B (8-bit)", *_ci_row(pc["frontier_minus_comparator"])),
            ("Prediction shown\nminus hidden\n(Qwen3.5 122B)", *_ci_row(pc["shown_minus_hidden"]))]
    for y, (lab, d, lo, hi) in zip([1, 0], crow):
        b.plot([lo, hi], [y, y], color=ORANGE, lw=1.4)
        b.plot(d, y, "o", color=ORANGE, ms=4)
    b.axvline(0, color="black", lw=0.6)
    b.set_yticks([1, 0])
    b.set_yticklabels([r[0] for r in crow], fontsize=6.0)
    b.set_ylim(-0.6, 1.6)
    b.set_xlim(-0.015, 0.015)
    b.set_xlabel("Paired held-out AUROC difference", fontsize=6.8)
    b.set_title("b  Model scale; prediction\nshown vs hidden (channel 2)", fontsize=7, loc="left")
    b.tick_params(axis="x", labelsize=6.0)

    labs = [lab for _, lab in EXPLAINERS]
    ys = list(range(len(EXPLAINERS)))[::-1]
    for k, (name, col, off) in enumerate((("probability", BLUE, 0.22), ("verdict", GREY, 0.0),
                                          ("argued", GREEN, -0.22))):
        for y, (tag, _) in zip(ys, EXPLAINERS):
            r = ex[tag][name]["auroc"]
            c.plot([r["ci"][0], r["ci"][1]], [y + off] * 2, color=col, lw=1.0)
            c.plot(r["auroc"], y + off, "o", color=col, ms=3,
                   label={"probability": "Probability (hidden)", "verdict": "Verdict",
                          "argued": "Argued direction (judge)"}[name] if y == ys[0] else None)
    rule = res["validity"]["verdict"]["auroc"]
    c.axvspan(rule["ci"][0], rule["ci"][1], color=GREY, alpha=0.15, lw=0)
    c.axvline(rule["auroc"], color=GREY, lw=0.8, ls=":")
    c.axvline(0.5, color="black", lw=0.6)
    c.axvline(res["model_A"]["auroc"], color=BLUE, lw=0.7, ls="-.")
    c.text(res["model_A"]["auroc"], -0.95, "model A", fontsize=5.6, color=BLUE, ha="center")
    c.text(rule["auroc"], -0.95, "rule\ncontrol", fontsize=5.6, color=GREY, ha="center")
    c.set_yticks(ys)
    c.set_yticklabels(labs, fontsize=6.0)
    c.set_xlim(0.42, 0.76)
    c.set_ylim(-1.2, len(EXPLAINERS) - 0.4)
    c.set_xlabel("AUROC of the readout alone", fontsize=6.8)
    c.set_title("c  Readouts by explainer\n(channels 3 and 4)", fontsize=7, loc="left")
    c.tick_params(axis="x", labelsize=6.0)
    c.legend(fontsize=5.4, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False)
    for axx in (a, b, c):
        for s in ("top", "right"):
            axx.spines[s].set_visible(False)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig2_channels.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def figure3() -> None:
    res, _ = _load()
    ex = res["explainers"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300, sharey=True)
    ys = list(range(len(EXPLAINERS)))[::-1]
    vcol = {"-1": "#D98880", "0": "#D5D8DC", "1": GREEN}
    vlab = {"-1": "too high", "0": "about right", "1": "too low"}
    acol = {"-2": "#B03A2E", "-1": "#D98880", "0": "#D5D8DC", "1": "#82C091", "2": "#2E8B57"}
    for y, (tag, _) in zip(ys, EXPLAINERS):
        for axx, name, cmap, keys in ((a, "verdict", vcol, ("-1", "0", "1")),
                                      (b, "argued", acol, ("-2", "-1", "0", "1", "2"))):
            dist = ex[tag][name]["distribution"]
            total = sum(dist.values())
            left = 0.0
            for k in keys:
                share = dist.get(k, 0) / total
                axx.barh(y, share, left=left, color=cmap[k], edgecolor="white", lw=0.4,
                         label=(vlab[k] if name == "verdict" else k) if y == ys[0] else None)
                left += share
    a.set_yticks(ys)
    a.set_yticklabels([lab for _, lab in EXPLAINERS], fontsize=6.4)
    for axx, title in ((a, "a  Verdict (TAXAI prompt)"), (b, "b  Argued direction (judge, verdict removed)")):
        axx.set_xlim(0, 1)
        axx.set_xlabel("Share of 776 cases", fontsize=6.8)
        axx.set_title(title, fontsize=7.2, loc="left")
        axx.tick_params(axis="x", labelsize=6.2)
        axx.legend(fontsize=5.6, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
        for s in ("top", "right"):
            axx.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_readout_distributions.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    figure1()
    figure2()
    figure3()
    logger.info("wrote fig1_three_agents, fig2_channels, fig3_readout_distributions")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
