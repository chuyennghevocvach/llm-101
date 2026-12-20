"""Two causal Transformer blocks for lesson 005."""

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention


class TransformerBlock(nn.Module):
    """Mix information from earlier characters, then process each position."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()

        if heads <= 0 or width % heads != 0:
            raise ValueError("width must be divisible by heads")

        self.heads = heads
        self.head_size = width // heads

        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)

        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Keep the shape, for example [16, 64, 64], through both residual steps."""
        batch, length, width = x.shape

        # Produce queries, keys and values at every position.
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)

        # [B, T, C] -> [B, heads, T, head_size]
        shape = (batch, length, self.heads, self.head_size)
        q = q.reshape(shape).transpose(1, 2)
        k = k.reshape(shape).transpose(1, 2)
        v = v.reshape(shape).transpose(1, 2)

        # PyTorch exposes this callable through a native binding.
        # pylint: disable-next=not-callable
        attended = scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=0.0,
        )

        # Combine the heads into [B, T, C].
        attended = attended.transpose(1, 2).reshape(batch, length, width)

        x = x + self.projection(attended)
        x = x + self.feedforward(self.norm2(x))
        return x


class TinyGPT(nn.Module):
    """Predict one row of next-character scores per input position."""

    def __init__(self, vocab_size: int, block_size: int = 64) -> None:
        super().__init__()

        if vocab_size <= 0 or block_size <= 0:
            raise ValueError("Sizes must be positive")

        width = 64
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(block_size, width)

        self.blocks = nn.Sequential(
            TransformerBlock(width, heads=4),
            TransformerBlock(width, heads=4),
        )

        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Accept token IDs [B, T] and return logits [B, T, V]."""
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("Expected torch.long input [B, T]")

        length = tokens.shape[1]
        if not 1 <= length <= self.block_size:
            raise ValueError("Invalid sequence length")

        positions = torch.arange(length, device=tokens.device)

        x = self.token_embedding(tokens)
        x = x + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.final_norm(x)
        return self.lm_head(x)
