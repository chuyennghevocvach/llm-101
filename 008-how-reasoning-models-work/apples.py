"""Grade four handwritten replies to Sam's question and calculate advantages.

This exercise uses only the standard library. The probabilities, clipping
and weight update in Sections 5.2 and 5.3 are a separate pencil calculation.
"""

import json
from pathlib import Path
from statistics import mean, pstdev

WORDS = "zero one two three four five six seven eight nine".split()


def counts(start: int, given: int, returned: int) -> str:
    """Work out the two counts from the numbers supplied alongside the story."""
    # Bea can give back at most what she received. With this restriction
    # neither count falls below zero or exceeds the last index in WORDS.
    if not 0 <= returned <= given <= start < len(WORDS):
        raise ValueError("Use 0 <= returned <= given <= start <= 9.")

    # Sam starts with 5. The result of 5 - 2 becomes the input to 3 + 1.
    # WORDS[3] and WORDS[4] give the exact target "three then four".
    after_gift = start - given
    after_return = after_gift + returned
    return f"{WORDS[after_gift]} then {WORDS[after_return]}"


def advantages(scores: list[int]) -> list[float]:
    """Compare replies to one question, keeping their original order.

    This is the group calculation in Group Relative Policy Optimization
    (GRPO). A positive advantage means a reply scored above the group mean.
    """
    if not scores:
        raise ValueError("A group needs at least one answer.")

    # The strict grader gives [1, 0, 0, 0]. Subtracting 0.25 leaves one
    # +0.75 and three -0.25 differences. pstdev treats these four replies
    # as the whole group, so it divides the sum of squares by 4, not 3.
    # The spread is sqrt((0.75**2 + 3 * 0.25**2) / 4), about 0.433.
    average = mean(scores)
    spread = pstdev(scores)
    if spread == 0:
        # Four successes tie just as four failures do. There is no relative
        # preference to learn here, and dividing by zero would fail.
        return [0.0] * len(scores)

    # +0.75 / 0.433 gives about +1.73. Each miss gets about -0.58.
    # Keep full precision here and round only when printing the table.
    return [(score - average) / spread for score in scores]


def main() -> None:
    """Print both grades, the strict grader's advantages and four text prefixes."""
    example = json.loads(
        Path(__file__).with_name("apples.json").read_text(encoding="utf-8")
    )
    # The English question is for the reader. Changing its wording alone
    # won't change the answer key, which comes from these three fields.
    target = counts(example["start"], example["given"], example["returned"])
    final_word = target.split()[-1]
    answers = example["answers"]

    # Both graders see the same replies. The slice [-1:] gives ["four"]
    # for "two then four" and [] for a blank reply. int turns a match into 1.
    last_only = [int(answer.split()[-1:] == [final_word]) for answer in answers]

    # An exact match also checks the first count, order, "then" and spaces.
    # Even "3, 4" earns zero. Chapter 005 uses a different, first-word test.
    both = [int(answer == target) for answer in answers]

    # "two then four" would get +1 under last_only ([1, 1, 0, 0]).
    # With both ([1, 0, 0, 0]) that same reply falls below the mean.
    relative = advantages(both)
    print(example["question"])
    print(f"Expected: {target}")
    print("Answer             Last only   Both    Advantage (both)")
    for answer, last, score, advantage in zip(
        answers, last_only, both, relative, strict=True
    ):
        print(f"{answer:18} {last:9} {score:6} {advantage:+12.2f}")

    # Slice the known target. This shows what fits, without generating text.
    # At 13 characters the two spaces leave us at "three then fo". The
    # remaining "ur" needs two more positions. !r makes spaces visible
    # inside the quotes even if the slice ends partway through a reply.
    print("Character limit and visible text")
    for limit in example["budgets"]:
        print(f"{limit:2}  {target[:limit]!r}")


if __name__ == "__main__":
    main()
