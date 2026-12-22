"""Trace the kitchen-light example in Chapter 007, Sections 3.2 and 3.3.

The token IDs encode the supplied text with a shortened prompt. The original
application reported a reply, but we don't have its token probabilities.
We invent two scores for the arithmetic and never load or train SmolLM2.
"""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
IGNORE = -100


def write_mask(prompt: list[int], answer: list[int], pieces: dict[str, str]) -> None:
    """Replace mask.csv with one row per token, counting positions from 1.

    The input column keeps the whole conversation. The label column marks
    which tokens to grade. Each prediction uses the text through the row before its target.
    """
    # The system and user messages take 11 tokens each. Opening the assistant
    # turn takes 4 more, including the newline. Keep all 26 as context, but
    # use -100 in the answer key so we only grade the 24 reply tokens.
    inputs = prompt + answer
    labels = [IGNORE] * len(prompt) + answer

    # Like the second m in emma, the next token is still hidden when we
    # predict it. The CSV keeps the labels in place. To grade a prediction,
    # pair inputs[i] with labels[i + 1], using zero-based Python indices.
    #
    # Last input read          Next target
    # position 26, newline  -> position 27, {"         (ID 39428)
    # position 30, ":"      -> position 31, turn       (ID 20589)
    # position 49, }}       -> position 50, <|im_end|> (ID 2)
    #
    # So labels[25] ignores the newline itself, but inputs[25] is still
    # the last token we read before the first graded target, labels[26].
    with (HERE / "mask.csv").open("w", encoding="utf-8", newline="") as output:
        rows = csv.writer(output, lineterminator="\n")
        rows.writerow(["position", "piece", "input_id", "label"])
        for position, (token, label) in enumerate(zip(inputs, labels, strict=True), 1):
            # JSON keys are strings. ID 198 looks up a real newline, which
            # we display as two characters so it fits on one CSV line.
            piece = pieces[str(token)].replace("\n", r"\n")
            rows.writerow([position, piece, token, label])


def training_step(target: str, other: str) -> dict[str, float]:
    """Return the target probability and loss before and after one toy update.

    We adjust two scores directly. In supervised fine-tuning the model scores
    its whole vocabulary and the optimizer adjusts trainable weights instead.
    """
    # Only the answer key tells us that "turn" is correct. We borrow "un"
    # from the other reply so we can do softmax with just two choices.
    scores = {target: 0.0, other: math.log(3)}
    result = {}
    for stage in ("before", "after"):
        # Softmax turns the two scores into shares of a total. On the first
        # pass exp(0) = 1 and exp(ln(3)) = 3, so "turn" gets 1/4 and "un" 3/4.
        target_exp = math.exp(scores[target])
        other_exp = math.exp(scores[other])
        total = target_exp + other_exp
        probability = target_exp / total

        # The loss at this one position starts at -ln(0.25) = 1.386294.
        # Round only the printed results. Use full precision for the update.
        result[f"{stage}_probability"] = round(probability, 6)
        result[f"{stage}_loss"] = round(-math.log(probability), 6)

        if stage == "before":
            # Each slope is probability minus the answer key (1 or 0).
            # Compute both from the same prediction before changing a score.
            target_slope = probability - 1      # turn: 0.25 - 1 = -0.75
            other_slope = other_exp / total     # un:   0.75 - 0 = +0.75

            # With learning rate 1, subtract each slope once. The scores
            # become 0.75 and ln(3) - 0.75. On the second pass "turn" gets
            # about 2.117 / (2.117 + 1.417) = 59.9%, and the loss is 0.512459.
            scores[target] -= target_slope
            scores[other] -= other_slope
    return result


def main() -> None:
    """Find the first differing token, write the mask and print the example step."""
    example = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
    prompt = example["prompt_ids"]
    answer = example["target_ids"]
    alternative = example["alternative_ids"]
    pieces = example["pieces"]

    # Both replies start with {"intent":" (IDs 39428, 591, 293, 25535).
    # They have different lengths, but we only need the first mismatch.
    for offset, (target_id, other_id) in enumerate(zip(answer, alternative)):
        if target_id != other_id:
            break
    else:
        raise ValueError("The exercise needs two replies with different next tokens.")

    # The fifth reply token has offset 4. Count from 1 in the full example
    # and it lands at 26 + 4 + 1 = 31, just after the shared opening.
    position = len(prompt) + offset + 1
    target = pieces[str(target_id)]  # 20589 -> "turn"
    other = pieces[str(other_id)]    #   419 -> "un"
    result = {
        "position": position,
        "target": target,
        "alternative": other,
        **training_step(target, other),
    }

    # Only the intended reply belongs in the supervised example. The
    # alternative is a separate continuation of the same prompt.
    write_mask(prompt, answer, pieces)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
