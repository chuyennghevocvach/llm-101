"""Trace answer-only labels and one illustrative two-token training step."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
IGNORE = -100


def write_mask(prompt: list[int], answer: list[int], pieces: dict[str, str]) -> None:
    """Write one row per token. Positions start at 1, as in the article."""
    # Keep the 26 prompt IDs as input. Only their copies in labels are ignored.
    inputs = prompt + answer
    labels = [IGNORE] * len(prompt) + answer
    with (HERE / "mask.csv").open("w", encoding="utf-8", newline="") as output:
        rows = csv.writer(output, lineterminator="\n")
        rows.writerow(["position", "piece", "input_id", "label"])
        for position, (token, label) in enumerate(zip(inputs, labels, strict=True), 1):
            # Print the newline after "assistant" on a single CSV row.
            piece = pieces[str(token)].replace("\n", r"\n")
            rows.writerow([position, piece, token, label])


def training_step(target: str, other: str) -> dict[str, float]:
    """Adjust two example scores once, with a learning rate of 1."""
    # exp(0) = 1 and exp(ln 3) = 3. The target starts with 1/4 of the mass.
    scores = {target: 0.0, other: math.log(3)}
    result = {}
    for stage in ("before", "after"):
        total = sum(math.exp(score) for score in scores.values())
        probability = math.exp(scores[target]) / total
        result[f"{stage}_probability"] = round(probability, 6)
        result[f"{stage}_loss"] = round(-math.log(probability), 6)
        if stage == "before":
            # For "turn" the gradient is p - 1. For "un" it is 1 - p.
            scores[target] -= probability - 1
            scores[other] -= 1 - probability
    return result


def main() -> None:
    """Read the supplied tokenization and locate the first differing answer token."""
    example = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
    prompt = example["prompt_ids"]
    answer = example["target_ids"]
    pieces = example["pieces"]
    for offset, (good, bad) in enumerate(zip(answer, example["alternative_ids"])):
        if good != bad:
            break
    else:
        raise ValueError("The exercise needs two replies with different next tokens.")

    # The first four answer tokens match. Token 26 + 4 + 1 is the first choice.
    target, other = pieces[str(good)], pieces[str(bad)]
    result = {
        "position": len(prompt) + offset + 1,
        "target": target,
        "alternative": other,
        **training_step(target, other),
    }
    write_mask(prompt, answer, pieces)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
