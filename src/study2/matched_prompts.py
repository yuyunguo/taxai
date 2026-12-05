"""Build an independent prompt file for the matched prediction-display substudy."""

import argparse
import json
from pathlib import Path

from .judge import prediction_line
from .runner import read_jsonl


def write_matched_prompts(source: Path, output: Path) -> int:
    predictions: dict[str, str] = {}
    hidden: dict[str, str] = {}
    for row in read_jsonl(source):
        case = row["case_id"]
        condition = row["condition"]
        if condition == "taxai":
            target, prompt = predictions, prediction_line(row["prompt"])
        elif condition == "elicit_no_pred":
            target, prompt = hidden, row["prompt"]
        else:
            continue
        if case in target:
            raise ValueError(f"Duplicate {condition} prompt for {case}")
        target[case] = prompt
    if not hidden or predictions.keys() != hidden.keys():
        raise ValueError("Each case must have both TAXAI and hidden-prediction prompts")

    with output.open("x") as stream:
        for case, prompt in hidden.items():
            row = {
                "case_id": case,
                "condition": "elicit_with_pred_matched",
                "prompt": f"{predictions[case]}\n{prompt}",
            }
            stream.write(json.dumps(row) + "\n")
    return len(hidden)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(f"Wrote {write_matched_prompts(args.prompts, args.out)} matched prompts")


if __name__ == "__main__":
    main()
