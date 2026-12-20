"""Step 2. Count what follows each prefix of each training passage."""

import json
from collections import Counter
from pathlib import Path

from tokenizer import encode


def main() -> None:
    """Count next tokens in the training passages and save the model."""
    vocabulary = json.loads(Path("tokenizer.json").read_text(encoding="utf-8"))
    passages = Path("training.txt").read_text(encoding="utf-8").splitlines()

    # Counter starts each pair at zero. Each line adds one vote for
    # " thirsty" after "I was", so the count grows from 0 to 4.
    counts = Counter()
    for passage in passages:
        ids = encode(passage, vocabulary)

        # Start with one token of context, then grow it one position at a time.
        # Position 1: [0]    ("I")     -> 1 (" was")
        # Position 2: [0, 1] ("I was") -> 2 (" thirsty")
        for position in range(1, len(ids)):
            # Convert [0, 1] to (0, 1) so it can be part of a dictionary key.
            context = tuple(ids[:position])
            next_id = ids[position]
            counts[context, next_id] += 1

    # Each pair gets one row in model.json. For "I was", the row is
    # {"context": [0, 1], "next_id": 2, "count": 4}.
    # The full 12-token prompt gets two rows: " glass" (3) and " bottle" (1).
    rows = []
    for (context, next_id), count in counts.items():
        row = {"context": context, "next_id": next_id, "count": count}
        rows.append("  " + json.dumps(row))

    table = ",\n".join(rows)
    Path("model.json").write_text("[\n" + table + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    main()
