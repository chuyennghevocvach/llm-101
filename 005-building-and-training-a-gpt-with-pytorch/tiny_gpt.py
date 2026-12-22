"""Follow one character through Chapter 005's two Transformer blocks.

Start at TinyGPT.forward with the IDs for "Tom". When you reach self.blocks,
follow TransformerBlock.forward twice, once with each block's own weights.
The numerical examples below use the story model just after initialization
with torch.manual_seed(42), before any updates. See README.md to try it.
"""

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention


class TransformerBlock(nn.Module):
    """Let each position read up to itself, then refine each row separately."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()

        if heads <= 0 or width % heads != 0:
            raise ValueError("width must be divisible by heads")

        # Each of four heads gets 64 / 4 = 16 numbers per position.
        # Changing the number of heads must still leave equal-sized groups.
        self.heads = heads
        self.head_size = width // heads

        # One linear layer does the work of three tables. Each of its
        # 192 outputs uses 64 weights and a bias, so qkv alone has
        # 192 * (64 + 1) = 12,480 parameters, shared across all positions.
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)

        # In a full batch the middle layer sees [16, 64, 256]. GELU
        # changes each entry separately, e.g. -1 becomes about -0.16.
        # Returning to width 64 lets us add the result to the input row.
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return one updated row per input row, preserving [batch, length, width]."""
        batch, length, width = x.shape

        # LayerNorm uses the 64 numbers in each row to center and rescale
        # that row. Keep x for the first addition. Split the last dimension
        # of the qkv output into queries, keys and values, 64 numbers apiece.
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)

        # For each of q, k and v, reshape splits the width into heads.
        # Transpose puts each head's positions together for attention.
        # [16, 64, 64] -> [16, 64, 4, 16] -> [16, 4, 64, 16]
        # q[0, 1, 2] is now the second head's query at the third character
        # of the first passage. It has 16 entries.
        shape = (batch, length, self.heads, self.head_size)
        q = q.reshape(shape).transpose(1, 2)
        k = k.reshape(shape).transpose(1, 2)
        v = v.reshape(shape).transpose(1, 2)

        # At m in "Tom r", compare its query with the keys at T, o and m.
        # Divide each dot product by sqrt(16) = 4. The causal mask hides
        # the space and r. Softmax over positions gives the first head in
        # block 1 about 23.84%, 41.77% and 34.39% of the three value rows.
        # The output layer later scores possible next characters.
        #
        # PyTorch exposes this callable through a native binding.
        # pylint: disable-next=not-callable
        attended = scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=0.0,
        )

        # Put positions back before heads, then join the four lists of
        # 16 at each position. Reshaping without swapping back would mix
        # numbers from different positions into the same row.
        attended = attended.transpose(1, 2).reshape(batch, length, width)

        # First residual addition. Add the adjustment to the original x.
        # For m in "Tom", block 1 gives -1.230653 + 0.155562 = -1.075091
        # for the first entry (rounded).
        # The diagram calls this sum y. Here we reuse the name x.
        x = x + self.projection(attended)

        # Second residual addition. Each row now works on its own. Add
        # the adjustment to the first sum, giving about -0.777418 for m.
        x = x + self.feedforward(self.norm2(x))
        return x


class TinyGPT(nn.Module):
    """Score every possible next token using a fixed vocabulary and context.

    The story model uses 36 characters. check_gpt.py uses the same design
    with six tokens and different weights for a separate masking exercise.
    """

    def __init__(self, vocab_size: int, block_size: int = 64) -> None:
        super().__init__()

        if vocab_size <= 0 or block_size <= 0:
            raise ValueError("Sizes must be positive")

        width = 64
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(block_size, width)

        # Two instances have separate weights. In block 2 the row at o
        # can already carry information about T gathered in block 1.
        self.blocks = nn.Sequential(
            TransformerBlock(width, heads=4),
            TransformerBlock(width, heads=4),
        )

        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Map integer IDs [B, T] to raw next-token scores [B, T, V].

        B counts passages, T counts positions and V is the vocabulary size.
        A single "Tom" gives [1, 3, 36]. A full batch gives [16, 64, 36].
        """
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("Expected torch.long input [B, T]")

        length = tokens.shape[1]
        if not 1 <= length <= self.block_size:
            raise ValueError("Invalid sequence length")

        positions = torch.arange(length, device=tokens.device)

        # "Tom" is [[10, 26, 24]]. Look up token row 24 for m and add
        # position row 2. Their first entries sum to about
        # -0.849680 + (-0.380973) = -1.230653. All passages use the same
        # position table. The full batch grows from [16, 64] to [16, 64, 64].
        x = self.token_embedding(tokens)
        x = x + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.final_norm(x)
        # One dot product per possible next token. For "Tom", column 0
        # at position 2 scores a space. Keep all 36 logits for cross-entropy.
        # To read probabilities instead, apply softmax across those columns.
        return self.lm_head(x)
