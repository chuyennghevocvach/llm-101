"""Trace the middle letter of cat through two fixed attention heads.

Read lesson_input and lesson_layer for the numbers in Chapter 004.
Follow project, attention_weights and forward to see where they go.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Mix positions in an unpadded batch and return one vector per token."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads:
            raise ValueError(
                "Choose positive dimensions with width divisible by heads."
            )
        # Four numbers per letter split evenly into two pairs. Each head
        # compares its own two numbers, so its scale depends on 2, not 4.
        self.heads = heads
        self.head_size = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return Q, K and V in [batch, head, position, component] order."""
        batch, length, _ = x.shape
        # One multiplication does all three projections. In "cat" it
        # turns [1, 3, 4] into [1, 3, 12]. Split the last axis (dim=-1)
        # into three groups of four numbers, one group each for Q, K and V.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # At "a", [1, 1, -1, -1] becomes two queries [[1, 1], [-1, -1]].
        # Reshape first, then swap axes 1 and 2 so each head has all
        # three letters together. Each tensor now has shape [1, 2, 3, 2].
        shape = (batch, length, self.heads, self.head_size)
        return (
            q.reshape(shape).transpose(1, 2),
            k.reshape(shape).transpose(1, 2),
            v.reshape(shape).transpose(1, 2),
        )

    def attention_weights(self, q: Tensor, k: Tensor) -> Tensor:
        """Return each head's shares in [batch, head, receiver, source] order."""
        length = q.size(-2)
        # Transposing the last two axes puts each key in a column.
        # In head 1, query "a" times key "c" gives 1*1 + 1*1 = 2.
        # Across c, a, t the row is [2, 0, 4] before division by sqrt(2).
        # Longer keys can produce larger dot products, hence the scaling.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)

        # tril keeps the lower triangle, including the current letter.
        # Both heads use the same mask. In "cat", row 1 (the second row)
        # is [True, True, False]. The ~ selects only the hidden "t" there.
        allowed = torch.ones(length, length, device=q.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))

        # Softmax normalizes across sources. At "a", head 1 takes the
        # exponentials [4.11325, 1, 0] and divides each by 5.11325.
        # Masking with 0 would give "t" exp(0) = 1 and leak about 16.4%.
        return torch.softmax(scores, dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        """Mix the visible values at each position and keep [batch, length, width]."""
        batch, length, width = x.shape
        q, k, v = self.project(x)
        weights = self.attention_weights(q, k)
        # The weights say how much to take from each input position.
        # At z[0, 0, 1], the first head combines the three value vectors:
        # 0.80443 * [2, 0] + 0.19557 * [0, 2] + 0 * [10, 10].
        z = weights @ v
        # Swap back to [batch, position, head, component] before joining.
        # Otherwise we'd join adjacent letters in head 1 instead of the
        # two heads' answers for the same letter.
        joined = z.transpose(1, 2).reshape(batch, length, width)
        return self.output(joined)


def lesson_input(word: str) -> Tensor:
    """Encode one word. For cat, return one batch of three four-number rows."""
    # A single 1 selects a row of the projection table. For example,
    # [0, 1, 0, 0] picks row 1 for "a" in both "cat" and "bat".
    # The -1 for "r" negates the "t" row, giving us a different future
    # letter without needing a fifth input component.
    letters = {
        "c": [1, 0, 0, 0],
        "a": [0, 1, 0, 0],
        "t": [0, 0, 1, 0],
        "b": [0, 0, 0, 1],
        "r": [0, 0, -1, 0],
    }
    return torch.tensor([[letters[letter] for letter in word]], dtype=torch.float64)


@torch.no_grad()
def lesson_layer() -> CausalSelfAttention:
    """Set all weights explicitly so the two heads reproduce the article."""
    layer = CausalSelfAttention(width=4, heads=2).double()
    # Rows are c, a, t, b. Give "c" and "b" the same key so changing
    # the first letter preserves the shares at "a". Their values differ
    # only in sign, so we can see which one contributed to the sum.
    query = torch.tensor([[1, 0], [1, 1], [0, 1], [1, 0]])
    key = torch.tensor([[1, 1], [1, -1], [2, 2], [1, 1]])
    value = torch.tensor([[2, 0], [0, 2], [10, 10], [-2, 0]])
    # The heads share keys and values for this example. Negating the
    # query changes the allowed scores at "a" from [2, 0] to [-2, 0]
    # before scaling. Now head 2 gives the larger share to "a".
    table = torch.cat([query, -query, key, key, value, value], dim=1)
    # nn.Linear computes x @ weight.T. Storing table.T gives x @ table.
    # The identity matrix leaves both pairs visible in the printed result.
    layer.qkv.weight.copy_(table.T)
    layer.output.weight.copy_(torch.eye(4))
    return layer


@torch.no_grad()
def main() -> None:
    """Check both heads against PyTorch, then change one letter at a time."""
    layer = lesson_layer()
    x = lesson_input("cat")
    q, k, v = layer.project(x)
    # Select word 0, both heads, receiver 1 ("a"), all three sources.
    # These are shares of c, a, t, not probabilities of the next letter.
    shares = layer.attention_weights(q, k)[0, :, 1, :]
    expected_shares = x.new_tensor([[0.80443, 0.19557, 0], [0.19557, 0.80443, 0]])
    torch.testing.assert_close(shares, expected_shares, atol=0.000005, rtol=0)
    # The hidden column must be exactly zero, even before rounding.
    torch.testing.assert_close(shares[:, 2], x.new_zeros(2), atol=0, rtol=0)

    result = layer(x)
    # Check all three positions against PyTorch's built-in calculation.
    # Its output still has a head axis, so join the pairs before comparing.
    reference = F.scaled_dot_product_attention(  # pylint: disable=not-callable
        q, k, v, is_causal=True
    )
    torch.testing.assert_close(result, reference.transpose(1, 2).reshape_as(x))

    # Allow half a unit in the fifth decimal place for the printed example.
    expected = x.new_tensor([1.60886, 0.39114, 0.39114, 1.60886])
    torch.testing.assert_close(result[0, 1], expected, atol=0.000005, rtol=0)
    for word in ("cat", "bat", "car", "ca"):
        output = layer(lesson_input(word))
        if word == "bat":
            # At "a", only the first component of each pair changes sign.
            # The chapter uses that sign as a handwritten clue for t or r.
            torch.testing.assert_close(
                output[0, 1], result[0, 1] * x.new_tensor([-1, 1, -1, 1])
            )
        else:
            # Compare positions 0 and 1 before rounding. In "car" the r
            # is masked at both positions. In "ca" it doesn't exist yet.
            torch.testing.assert_close(output[:, :2], result[:, :2])
        numbers = ", ".join(f"{number:.5f}" for number in output[0, 1].tolist())
        print(f"{word:3}  a  [{numbers}]")


if __name__ == "__main__":
    main()
