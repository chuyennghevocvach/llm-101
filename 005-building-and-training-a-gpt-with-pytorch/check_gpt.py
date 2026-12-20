"""Check TinyGPT on two endings to the kite story. No training data needed."""

import torch

from tiny_gpt import TinyGPT


def main() -> None:
    """Compare every shared position, including the one predicting the noun."""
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
    with torch.no_grad():
        logits = model(tokens)
        # A third input ends exactly where the two sentences still agree.
        prefix = model(tokens[:1, :3])

    print("Logits:", list(logits.shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    if logits.shape != (2, 5, 6):
        raise AssertionError(
            "Expected six next-token scores at each of five positions."
        )

    # Compare all six scores after 'Tom', 'Tom brought' and 'Tom brought a'.
    torch.testing.assert_close(logits[0, :3], logits[1, :3], rtol=1e-5, atol=1e-6)
    print("Changing the ending preserved the first 18 scores.")

    # Removing the ending should also leave those scores unchanged.
    torch.testing.assert_close(logits[:1, :3], prefix, rtol=1e-5, atol=1e-6)
    print("Removing the ending preserved the first 18 scores.")


if __name__ == "__main__":
    main()
