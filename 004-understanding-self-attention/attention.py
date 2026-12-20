"""Lesson 004. Trace two attention heads without training or downloading a model."""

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
        self.heads = heads
        self.head_size = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Give each head its own table of queries, keys and values."""
        batch, length, _ = x.shape
        # Each letter gets 12 numbers, four each for Q, K and V.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # In "cat", each [1, 3, 4] becomes [1, 2, 3, 2].
        shape = (batch, length, self.heads, self.head_size)
        return (
            q.reshape(shape).transpose(1, 2),
            k.reshape(shape).transpose(1, 2),
            v.reshape(shape).transpose(1, 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Preserve input shape [batch, length, width]."""
        batch, length, width = x.shape
        q, k, v = self.project(x)
        # At 'a', head 1 scores c, a, t as [2, 0, 4] before scaling.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        allowed = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
        # Row 2 is [True, True, False]. Only 't' gets minus infinity.
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        z = weights @ v
        # Put both pairs for 'a' beside each other before the output projection.
        joined = z.transpose(1, 2).reshape(batch, length, width)
        return self.output(joined)


def lesson_input(word: str) -> Tensor:
    """One four-number vector per letter, with a batch size of one."""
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
    # Rows correspond to c, a, t, b. For 'r', the input negates the 't' row.
    # Both heads use the same keys and values. Head 2 reverses the query.
    query = torch.tensor([[1, 0], [1, 1], [0, 1], [1, 0]])
    key = torch.tensor([[1, 1], [1, -1], [2, 2], [1, 1]])
    value = torch.tensor([[2, 0], [0, 2], [10, 10], [-2, 0]])
    table = torch.cat([query, -query, key, key, value, value], dim=1)
    # nn.Linear stores its weight transposed. Leave the four joined numbers intact.
    layer.qkv.weight.copy_(table.T)
    layer.output.weight.copy_(torch.eye(4))
    return layer


@torch.no_grad()
def main() -> None:
    """Check both heads against PyTorch, then change one letter at a time."""
    layer = lesson_layer()
    x = lesson_input("cat")
    q, k, v = layer.project(x)
    result = layer(x)
    # PyTorch binds this callable in native code. Pylint sees its docstring wrapper.
    reference = F.scaled_dot_product_attention(  # pylint: disable=not-callable
        q, k, v, is_causal=True
    )
    torch.testing.assert_close(result, reference.transpose(1, 2).reshape_as(x))

    # The paper calculation rounds each component to five decimal places.
    expected = x.new_tensor([1.60886, 0.39114, 0.39114, 1.60886])
    torch.testing.assert_close(result[0, 1], expected, atol=0.000005, rtol=0)
    for word in ("cat", "bat", "car", "ca"):
        output = layer(lesson_input(word))
        if word == "bat":
            # Changing only the past flips the first component of each pair.
            torch.testing.assert_close(
                output[0, 1], result[0, 1] * x.new_tensor([-1, 1, -1, 1])
            )
        else:
            # Replacing or removing the future must preserve both earlier rows.
            torch.testing.assert_close(output[:, :2], result[:, :2])
        numbers = ", ".join(f"{number:.5f}" for number in output[0, 1].tolist())
        print(f"{word:3}  a  [{numbers}]")


if __name__ == "__main__":
    main()
