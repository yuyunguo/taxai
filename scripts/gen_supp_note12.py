"""Supplementary Note 12 tables (Study 2) from aggregate JSON.

Inputs: results_v2/study2/study2_results.json, results_v2/study2/analyzer_gain.json.
Output: manuscript/supp_note12_tables.tex

Usage:
    python scripts/gen_supp_note12.py
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Sequence

logger = logging.getLogger(__name__)
RES = Path("results_v2/study2")
OUT = Path("manuscript/supp_note12_tables.tex")
EXPLAINERS = (("qwen2.5:14b", "qwen2.5:14b"), ("qwen2.5:32b", "qwen2.5:32b"),
              ("qwen2.5:72b-instruct-q8_0", "qwen2.5:72b (8-bit)"), ("gemma3:27b", "gemma3:27b"),
              ("gpt-oss:20b", "gpt-oss:20b"), ("gpt-oss:120b", "gpt-oss:120b"),
              ("Qwen/Qwen3.5-122B-A10B-FP8", "Qwen3.5-122B-A10B"))
PROVENANCE = (("qwen2.5:14b", "Q4\\_K\\_M", "Ollama", "1", "7cdf5a0187d5"),
              ("qwen2.5:32b", "Q4\\_K\\_M", "Ollama", "1", "9f13ba1299af"),
              ("qwen2.5:72b-instruct-q8\\_0", "Q8\\_0", "Ollama", "2", "23f2cb48bb9a"),
              ("gemma3:27b", "Q4\\_K\\_M", "Ollama", "1", "6be2e2ba6843"),
              ("gpt-oss:20b", "MXFP4", "Ollama", "1", "f38aa0c53da5"),
              ("gpt-oss:120b", "MXFP4", "Ollama", "1", "714d86958b6e"),
              ("Qwen/Qwen3.5-122B-A10B-FP8", "FP8", "vLLM 0.17.1", "4", "rev.\\ a099dee7"),
              ("llama3.3:70b-instruct-q8\\_0 (judge)", "Q8\\_0", "Ollama", "2", "d5b5e1b84868"))


def _f(x: float, signed: bool = True) -> str:
    s = f"{x:+.3f}" if signed else f"{x:.3f}"
    return f"${s}$" if x < 0 else s


def _lim(x: float) -> str:
    """CI limit; four decimals when three would print a nonzero limit as 0.000."""
    if 0 < abs(x) <= 0.0005:
        return f"${x:.4f}$" if x < 0 else f"{x:.4f}"
    return _f(x, False)


def _ci(d: Dict) -> str:
    lo, hi = d["ci"]
    return f"{_f(d['diff'])} [{_lim(lo)}, {_lim(hi)}]"


def _table(caption: str, label: str, cols: str, head: Sequence[str], rows: List[List[str]]) -> str:
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    return (f"\\begin{{table}}[h]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\scriptsize\n"
            f"\\resizebox{{\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n"
            + " & ".join(f"\\textbf{{{h}}}" for h in head) + " \\\\\n\\midrule\n" + body
            + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def main() -> None:
    res = json.loads((RES / "study2_results.json").read_text())
    ag = json.loads((RES / "analyzer_gain.json").read_text())
    ex, rq = res["explainers"], res["run_quality"]["explainers"]
    parts = []
    parts.append(_table(
        "\\textbf{Study 2 models and serving.} Identifier: Ollama model ID (first 12 hexadecimal digits of the digest) "
        "or Hugging Face checkpoint revision. All models ran on NVIDIA H100 80\\,GB GPUs and were verified fully on "
        "the GPU before each run; Ollama 0.40.21; vLLM container image SHA-256 63e1b6d9de35cad2a35ad275329aae3a"
        "04d81c3ee4fcbf4d49bd14186aca1203.",
        "tab:s2_models", "llccl", ["Model", "Quantization", "Runtime", "GPUs", "Identifier"],
        [[m, q, r, g, f"\\texttt{{{i}}}"] for m, q, r, g, i in PROVENANCE]))
    rows = []
    for tag, lab in EXPLAINERS:
        q = rq[tag]
        rows.append([lab, "1,552", str(q["empty"]), str(q["truncated"]), str(q["unparsed"]),
                     str(q["provider_flagged_refusal"]), str(ex[tag]["probability"]["n_missing"]),
                     str(ex[tag]["verdict"]["n_missing"])])
    jq = res["run_quality"]["judge"]
    mq = res["run_quality"]["matched"]
    rows.append(["Judge (5,432 ratings)", "5,432", str(jq["empty"]), str(jq["truncated"]), str(jq["unparsed"]),
                 str(jq["provider_flagged_refusal"]), "---", "---"])
    rows.append(["Matched arm (Qwen3.5-122B)", "776", str(mq["empty"]), str(mq["truncated"]), str(mq["unparsed"]),
                 str(mq["provider_flagged_refusal"]), "0", "---"])
    parts.append(_table(
        "\\textbf{Study 2 run quality.} Counts of responses. Missing probability or verdict: cases without a "
        "parsable readout (probability imputed with the explainer's median; verdict scored 0). A response can "
        "fall in more than one category; truncated: the generation reached its length limit.",
        "tab:s2_quality", "lccccccc",
        ["Arm", "Responses", "Empty", "Truncated", "Unparsed", "Refusal flag", "Missing prob.", "Missing verdict"],
        rows))
    for name, title in (("probability", "probability elicited with the prediction hidden (primary)"),
                        ("verdict", "verdict under the TAXAI instruction"),
                        ("argued", "judge's argued direction")):
        rows = []
        for tag, lab in EXPLAINERS:
            r = ex[tag][name]
            coef = r["coef_ci95"]
            m = lambda v: f"${v:.2f}$" if v < 0 else f"{v:.2f}"  # noqa: E731
            coef_s = m(r["coef"]) + (f" [{m(coef[0])}, {m(coef[1])}]" if coef else "")
            a = r["auroc"]
            rows.append([lab, f"{a['auroc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]", coef_s,
                         f"{r['p']:.3g}", _ci(r["shortfall_vs_control"]), r["class"].capitalize(),
                         {"open": "Open", "closed": "Closed", "inconclusive": "Inconclusive"}[r["study1_h1"]]])
        ctrl = "logit(model~B)" if name == "probability" else "the rule control"
        parts.append(_table(
            f"\\textbf{{Study 2 by explainer: {title}.}} AUROC alone with 95\\% CI. Coefficient: Firth "
            "logistic regression on logit(model~A) and the readout, with 95\\% Wald CI; $p$, likelihood ratio "
            f"(Holm across seven explainers: no rejection). Shortfall: held-out AUROC of model~A plus {ctrl} minus "
            "model~A plus the readout, simultaneous $1-0.05/7$ interval. Study~1 rule: the registered H1 "
            "classification at 0.60, for continuity.",
            f"tab:s2_{name}", "lcccccc",
            ["Explainer", "AUROC", "Coefficient", "$p$", "Shortfall", "Class", "Study 1 rule"], rows))
    rows = []
    for tag, lab in EXPLAINERS:
        r = ex[tag]["probability"]
        nl = r["oof_nonlinear_model_A"]
        rows.append([lab, _ci(r["oof_auroc_gain_over_model_A"]), _ci(nl["gain_over_model_A"]),
                     _ci(r["shortfall_vs_control"]), _ci(nl["shortfall_vs_control"])])
    rows.append(["Model~B (analyzer)", _ci(ag["linear"]["gain_B_over_A"]), _ci(ag["spline"]["gain_B_over_A"]),
                 "---", "---"])
    parts.append(_table(
        "\\textbf{Study 2 held-out gain and shortfall, linear and spline baseline.} Five shared stratified folds "
        "(seed 42); gains with paired 95\\% intervals; shortfalls with simultaneous $1-0.05/7$ intervals (spline "
        "shortfall: paired 95\\%). Spline: quadratic spline for logit(model~A), three knots on the training "
        f"range. Held-out AUROC of model~A {ag['linear']['heldout_auroc_model_A']:.3f} and of model~A plus model~B "
        f"{ag['linear']['heldout_auroc_model_A_plus_B']:.3f}; AUPRC {ag['linear']['heldout_auprc_model_A']:.3f} and "
        f"{ag['linear']['heldout_auprc_model_A_plus_B']:.3f}. The model~B row is an added descriptive quantity "
        "computed after the single analysis (deviation log).",
        "tab:s2_heldout", "lcccc",
        ["Readout", "Gain, linear", "Gain, spline", "Shortfall, linear", "Shortfall, spline"], rows))
    OUT.write_text("% Generated by scripts/gen_supp_note12.py; do not edit by hand.\n" + "\n".join(parts))
    logger.info(f"wrote {OUT}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
