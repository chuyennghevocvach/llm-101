"""Reproduce the two graders and the group calculation in lesson 008."""

import json
from pathlib import Path
from statistics import mean, pstdev

WORDS = "zero one two three four five six seven eight nine".split()


def counts(start: int, given: int, returned: int) -> str:
    """Return both counts in words for a transfer and a partial or full return."""
    if not 0 <= returned <= given <= start < len(WORDS):
        raise ValueError("Use 0 <= returned <= given <= start <= 9.")
    after_gift = start - given
    after_return = after_gift + returned
    return f"{WORDS[after_gift]} then {WORDS[after_return]}"


def advantages(scores: list[int]) -> list[float]:
    """Normalize one question's rewards using the full group as the population."""
    if not scores:
        raise ValueError("A group needs at least one answer.")
    spread = pstdev(scores)
    if spread == 0:
        # Four equally wrong answers give us no preference among them.
        return [0.0] * len(scores)
    average = mean(scores)
    return [(score - average) / spread for score in scores]


def main() -> None:
    """Score the authored answers and show where each character limit cuts off."""
    example = json.loads(
        Path(__file__).with_name("apples.json").read_text(encoding="utf-8")
    )
    target = counts(example["start"], example["given"], example["returned"])
    final_word = target.split()[-1]
    answers = example["answers"]

    # "two then four" gets a point here even though the first count is wrong.
    last_only = [int(answer.split()[-1:] == [final_word]) for answer in answers]
    # Compare the complete response, including the required word "then".
    both = [int(answer == target) for answer in answers]

    print(example["question"])
    print(f"Expected: {target}")
    print("Answer             Last only   Both    Advantage (both)")
    for answer, last, score, advantage in zip(
        answers, last_only, both, advantages(both), strict=True
    ):
        print(f"{answer:18} {last:9} {score:6} {advantage:+12.2f}")

    # This slices known text. There is no model sampling in this example.
    print("Character limit and visible text")
    for limit in example["budgets"]:
        print(f"{limit:2}  {target[:limit]!r}")


if __name__ == "__main__":
    main()
