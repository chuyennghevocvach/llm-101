"""Step 1. Give each token an ID and save the vocabulary in tokenizer.json.

>>> vocabulary = ["I", " was", " thirsty", "."]
>>> encode("I was thirsty.", vocabulary)
[0, 1, 2, 3]
>>> decode([0, 1, 2, 3], vocabulary)
'I was thirsty.'
"""

import json
import re
from pathlib import Path


def tokenize(text: str) -> list[str]:
    """Split 'a glass.' into ['a', ' glass', '.']."""
    # "I was thirsty." -> ["I", " was", " thirsty", "."]
    # Before |, " ?\w+" keeps one leading space with each word.
    # After |, "\W" matches the period or any leftover space.
    return re.findall(r" ?\w+|\W", text)


def encode(text: str, vocabulary: list[str]) -> list[int]:
    """Convert text to token IDs using zero-based positions in the vocabulary.

    Raise ValueError if a token is missing from the vocabulary.
    """
    # "I was thirsty. I" -> [0, 1, 2, 3, 4] in the kitchen vocabulary.
    # The first "I" has ID 0. The space in " I" makes it a different token.
    return [vocabulary.index(piece) for piece in tokenize(text)]


def decode(ids: list[int], vocabulary: list[str]) -> str:
    """Join the pieces directly because they already contain the spaces."""
    # [11, 12, 13, 3] -> [" glass", " of", " water", "."] -> " glass of water."
    return "".join(vocabulary[token_id] for token_id in ids)


def main() -> None:
    """Build the vocabulary from training.txt and save it in tokenizer.json."""
    passages = Path("training.txt").read_text(encoding="utf-8").splitlines()
    vocabulary: list[str] = []
    for passage in passages:
        for piece in tokenize(passage):
            # In " to the kitchen to get", both copies of " to" share ID 6.
            if piece not in vocabulary:
                vocabulary.append(piece)

    # Keep the list in this order. Both training and inference need
    # vocabulary[11] to mean " glass" and vocabulary[14] to mean " bottle".
    data = json.dumps(vocabulary, indent=2)
    Path("tokenizer.json").write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
