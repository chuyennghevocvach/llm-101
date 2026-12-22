"""Learn one pair from three lines, then encode a fresh copy of "ba ba"."""

from collections import Counter

LINES = ("ba", "ba ba", "ba ba")
BLUE_KITE = "The red kite was stuck in a tree. Tom ran home to get his blue kite."

# These three-number embeddings are made up so we can do the lookup by hand.
# The row index is the token ID. We give the new piece "ba" the last row.
ROWS = (
    [0.2, -0.1, 0.4],   # 0  "b"
    [0.5, 0.3, -0.2],   # 1  "a"
    [-0.3, 0.1, 0.6],   # 2  " "
    [0.7, -0.4, 0.2],   # 3  "ba"
)


def merge_pair(text: str, pair: str) -> list[str]:
    """Scan left to right, taking two characters on a match and one otherwise.

    >>> merge_pair("ba ba", "ba")
    ['ba', ' ', 'ba']

    For the blue kite we choose "e " by hand. The second character is a
    space. We get a match after The, kite, home and blue. The last kite
    ends in a period. Each match saves one position, keeping all the text.

    >>> pieces = merge_pair(BLUE_KITE, "e ")
    >>> len(BLUE_KITE), pieces.count("e "), len(pieces)
    (68, 4, 64)
    >>> "".join(pieces) == BLUE_KITE
    True
    """
    if len(pair) != 2:
        raise ValueError("Choose exactly two characters to merge.")
    pieces = []
    start = 0
    while start < len(text):
        # In "ba ba", the first match consumes indices 0 and 1. At index 2
        # keep the space, then take the second "ba" at indices 3 and 4.
        piece = pair if text.startswith(pair, start) else text[start]
        pieces.append(piece)
        start += len(piece)
    return pieces


def main() -> None:
    """Learn one merge rule and trace each resulting piece to its embedding."""
    # These characters each take one byte in UTF-8. The numbers below are
    # IDs we chose for our vocabulary, distinct from the bytes on disk.
    vocabulary = {"b": 0, "a": 1, " ": 2}
    counts: Counter[str] = Counter()
    for line in LINES:
        # A five-character line has four possible starts for a pair.
        # Slide ONE place at a time while counting, even after a match.
        # "ba ba" gives "ba", "a ", " b", "ba". Stop at each line break.
        for index in range(len(line) - 1):
            counts[line[index : index + 2]] += 1
    print("Pair counts:", dict(counts))

    # most_common(1) returns [("ba", 5)] because 1 + 2 + 2 = 5.
    # [0] takes the winning entry. We only need its spelling from now on.
    pair, _ = counts.most_common(1)[0]
    vocabulary[pair] = len(vocabulary)  # IDs 0, 1 and 2 are taken, so "ba" gets 3.
    print("Vocabulary:", vocabulary)

    text = "ba ba"
    print("Before:", [vocabulary[letter] for letter in text])
    # Apply the rule we just learned. There is no recount on the new input.
    pieces = merge_pair(text, pair)
    print("After:", [vocabulary[piece] for piece in pieces])

    # Positions 0 and 2 both hold ID 3. Both look up ROWS[3], so the first
    # number is 0.7 both times. We haven't mixed in any context yet.
    for position, piece in enumerate(pieces):
        token_id = vocabulary[piece]
        print(position, repr(piece), token_id, ROWS[token_id])


if __name__ == "__main__":
    main()
