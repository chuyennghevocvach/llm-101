"""Check TinyGPT on two endings to the kite story. No training data needed."""

import torch

from tiny_gpt import TinyGPT


def main() -> None:
    """Compare every shared position, including the one predicting the noun."""
    # This is a separate six-token example. Here "Tom" has a single ID
    # and 0 means period. In the story model "Tom" takes three IDs and
    # 0 means space. Seed 7 fixes the random weights for both checks.
    torch.manual_seed(7)
    model = TinyGPT(vocab_size=6).eval()

    # ID order: period, Tom, brought, a, ladder, kite.
    tokens = torch.tensor(
        [
            [1, 2, 3, 4, 0],  # Tom brought a ladder.
            [1, 2, 3, 5, 0],  # Tom brought a kite.
        ],
        dtype=torch.long,
    )
    # We want to see whether the future affects a prediction. The actual
    # winner can be nonsense with random weights. We need no gradients.
    with torch.no_grad():
        logits = model(tokens)
        # Keep the first sentence and only its first three tokens.
        # The slice :1 preserves the batch dimension, giving [[1, 2, 3]].
        # Now there is no future word to hide behind the causal mask.
        prefix = model(tokens[:1, :3])

    print("Logits:", list(logits.shape))
    # Each of the 30 extra IDs in the story model would add 64 input
    # and 64 output weights. 104,960 + 30 * 128 = 108,800.
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    if logits.shape != (2, 5, 6):
        raise AssertionError(
            "Expected six next-token scores at each of five positions."
        )

    # logits[0, 2, 4] scores "ladder" after "Tom brought a". Its value
    # should agree with logits[1, 2, 4] even though sentence 2 says "kite".
    # Check all 3 * 6 = 18 shared scores, allowing small rounding differences.
    # Checking only the winner could miss a change in the other five scores.
    torch.testing.assert_close(logits[0, :3], logits[1, :3], rtol=1e-5, atol=1e-6)
    print("Changing the ending preserved the first 18 scores.")

    # Compare the first sentence with the shortened input, both [1, 3, 6].
    # Passing both checks covers these inputs. A model that ignored every
    # earlier word would pass too.
    torch.testing.assert_close(logits[:1, :3], prefix, rtol=1e-5, atol=1e-6)
    print("Removing the ending preserved the first 18 scores.")


if __name__ == "__main__":
    main()
