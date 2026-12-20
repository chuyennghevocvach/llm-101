"""Build a character bigram table from independent words in training.txt."""

import json
from pathlib import Path


def training_pairs() -> tuple[str, list[tuple[int, int]]]:
    """Return the vocabulary and all adjacent pairs, preserving duplicates."""
    words = Path("training.txt").read_text(encoding="utf-8").splitlines()
    if not words or any(not word.isalpha() for word in words):
        raise ValueError("Use one word per line. The period marks word boundaries.")

    # IDs for ".abcrt" start at zero, so "a" is 1 and "t" is 5.
    chars = "." + "".join(sorted(set("".join(words))))
    pairs = []
    for word in words:
        # Starting afresh avoids a spurious transition between two words.
        # ".cat." gives (0, 3), (3, 1), (1, 5), (5, 0).
        ids = [chars.index(letter) for letter in "." + word + "."]
        pairs.extend(zip(ids, ids[1:]))
    return chars, pairs


def main() -> None:
    """Save the integer counts. Each row can be used as sampling weights."""
    chars, pairs = training_pairs()
    counts = [[0] * len(chars) for _ in chars]
    for current, following in pairs:
        counts[current][following] += 1

    # "a" has counts [0, 0, 0, 0, 1, 2]. Divide by 3 for probabilities.
    model = {"chars": chars, "rows": counts}
    Path("counts.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
