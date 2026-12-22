"""Learn a bigram table from the same pairs that count.py counts.

This optional exercise learns next-letter probabilities. The attention
example in the parent folder uses its own handpicked numbers.
"""

import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from count import training_pairs


def main() -> None:
    """Fit one score per ordered pair on the CPU and replace learned.json."""
    chars, pairs = training_pairs()
    # Each of three words gives four pairs including start and stop.
    # Transpose the 12 rows of two IDs into two lists of length 12.
    # For the first "cat", inputs start [0, 3, 1, 5], targets [3, 1, 5, 0].
    inputs, targets = torch.tensor(pairs).T
    size = len(chars)
    # A logit is a score before softmax. Six equal scores in each row
    # give every possible next character an initial probability of 1/6.
    logits = torch.nn.Parameter(torch.zeros(size, size, dtype=torch.float64))
    optimizer = torch.optim.SGD([logits], lr=1.0)

    for step in range(500):
        # Look up 12 rows of six scores. Indices 2, 6 and 10 all hold "a"
        # (ID 1). They share one row even though the targets are t, t, r.
        scores = logits[inputs]
        # Cross-entropy turns the raw scores into log probabilities and
        # averages the negative log probability of the 12 supplied targets.
        loss = cross_entropy(scores, targets)
        # Clear the previous gradients. Backward adds contributions from
        # repeated rows before the optimizer subtracts the gradient once.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 and "a" in chars:
            # For "a" followed by "t", the model initially expects 3 * 1/6
            # hits and sees 2. The mean loss has gradient (3/6 - 2)/12
            # = -0.125 at [1, 5]. A learning rate of 1 raises 0 to 0.125.
            row = logits[chars.index("a")].tolist()
            print("First scores after a:", [round(score, 6) for score in row])

    # Softmax across columns (dim=1) makes each row sum to one. In the
    # supplied learned.json, row 1 gives about 0.327752 to r and 0.661158
    # to t. The remaining columns (., a, b, c) still have a small share.
    # Export plain numbers so inference.py needs only the standard library.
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
