"""Learn one merge and look up the three resulting tokens by hand."""

from collections import Counter

LINES = ("ba", "ba ba", "ba ba")
# Illustrative parameters only. Rows 0, 1, 2 and 3 belong to b, a, space and ba.
ROWS = (
    [0.2, -0.1, 0.4],
    [0.5, 0.3, -0.2],
    [-0.3, 0.1, 0.6],
    [0.7, -0.4, 0.2],
)


def main() -> None:
    """Count pairs within lines, then apply the winning rule to a fresh input."""
    vocabulary = {"b": 0, "a": 1, " ": 2}
    counts: Counter[str] = Counter()
    for line in LINES:
        # "ba ba" contributes "ba", "a ", " b", "ba". Keep the spaces.
        for index in range(len(line) - 1):
            counts[line[index : index + 2]] += 1
    print("Pair counts:", dict(counts))

    pair, _ = counts.most_common(1)[0]
    vocabulary[pair] = len(vocabulary)
    print("Vocabulary:", vocabulary)

    text = "ba ba"
    print("Before:", [vocabulary[letter] for letter in text])
    pieces = []
    start = 0
    while start < len(text):
        # Consume two letters for "ba" or one character for the space.
        piece = pair if text.startswith(pair, start) else text[start]
        pieces.append(piece)
        start += len(piece)
    print("After:", [vocabulary[piece] for piece in pieces])
    for position, piece in enumerate(pieces):
        token_id = vocabulary[piece]
        print(position, repr(piece), token_id, ROWS[token_id])


if __name__ == "__main__":
    main()
