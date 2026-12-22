"""Build a character bigram table from independent words in training.txt."""

import json
from pathlib import Path


def training_pairs() -> tuple[str, list[tuple[int, int]]]:
    """Return the alphabet and one (input ID, target ID) per prediction."""
    words = Path("training.txt").read_text(encoding="utf-8").splitlines()
    if not words or any(not word.isalpha() for word in words):
        raise ValueError("Use one word per line. The period marks word boundaries.")

    # Only the alphabet drops duplicates. Both copies of "cat" still
    # count. Keep the same ID order for the rows and the columns.
    # Letter   .  a  b  c  r  t
    # ID       0  1  2  3  4  5
    chars = "." + "".join(sorted(set("".join(words))))
    pairs = []
    for word in words:
        # Start and stop each word separately. We want to predict a stop
        # after the t in "cat", even when the next line starts with c.
        ids = [chars.index(letter) for letter in "." + word + "."]
        # Shift ".cat." one place to line up the four questions and answers.
        # Input   ids[:-1]    0  3  1  5    . c a t
        # Target  ids[1:]     3  1  5  0    c a t .
        pairs.extend(zip(ids[:-1], ids[1:], strict=True))
    return chars, pairs


def main() -> None:
    """Write counts.json with one row per current letter and one column per target."""
    chars, pairs = training_pairs()
    # Make six independent rows. Adding one to counts[1][5] for "at"
    # must leave the counts for all other starting letters alone.
    counts = [[0] * len(chars) for _ in chars]
    for current, following in pairs:
        counts[current][following] += 1

    # "cat", "cat", "bar" give row 1 the counts [0, 0, 0, 0, 1, 2].
    # Swapping two endings to get "cat", "car", "bat" changes no count.
    # We kept "ba" and "ar" separately, so we lost whether they overlapped.
    model = {"chars": chars, "rows": counts}
    Path("counts.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
