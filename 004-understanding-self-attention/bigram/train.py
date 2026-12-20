"""Fit a second bigram table using the very same pairs as count.py."""

import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from count import training_pairs


def main() -> None:
    """Train on the CPU and export the probabilities needed for inference."""
    chars, pairs = training_pairs()
    inputs, targets = torch.tensor(pairs).T
    size = len(chars)
    logits = torch.nn.Parameter(torch.zeros(size, size, dtype=torch.float64))
    optimizer = torch.optim.SGD([logits], lr=1.0)

    for step in range(500):
        # All three examples with input "a" use row 1. Their targets are t, t, r.
        scores = logits[inputs]
        loss = cross_entropy(scores, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 and "a" in chars:
            # For the supplied data the first update gives score[1, 5] = 0.125.
            row = logits[chars.index("a")].tolist()
            print("First scores after a:", [round(score, 6) for score in row])

    # Save one distribution per character so inference needs only Python.
    with torch.no_grad():
        rows = torch.softmax(logits, dim=1).tolist()
    if "a" in chars:
        print("Column order:", chars)
        print("Probabilities after a:", [round(p, 6) for p in rows[chars.index("a")]])
    model = {"chars": chars, "rows": rows}
    Path("learned.json").write_text(
        json.dumps(model, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
