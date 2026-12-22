"""Estimate attention cache storage for one sequence in lesson 006."""

from argparse import ArgumentParser

BYTES_PER_MIB = 1024 * 1024
MAX_TOKENS = 131_072


def kv_widths(kv_heads: int, head_width: int) -> tuple[int, int]:
    """Return the key and value counts for one token in one block.

    Keep four query heads of width 16. In multi-head attention (MHA),
    each has its own key and value. In grouped-query attention (GQA),
    two queries can share each pair. In multi-query attention (MQA),
    all four queries read one pair.

    >>> kv_widths(2, 16)
    (32, 32)
    >>> [sum(kv_widths(heads, 16)) for heads in (4, 2, 1)]
    [128, 64, 32]
    """
    # With two KV heads we store 2 x 16 key numbers and as many values.
    # The next token makes fresh queries, so we can leave all 4 x 16
    # query numbers out of the cache even though we used them this step.
    width = kv_heads * head_width
    return width, width


def cache_bytes(
    blocks: int, widths: tuple[int, int], tokens: int, item_bytes: int
) -> int:
    """Count bytes for two stored vectors across all positions and blocks.

    Each width counts numbers. Only the final factor converts to bytes.
    The estimate excludes model weights, padding and temporary work space.
    """
    # Three tokens ("Tom", "ran", "home" in the hand example) and one
    # block with widths (32, 32) need 3 x 64 = 192 stored numbers.
    # At two bytes per number that is 384 bytes for this block. Each
    # additional block has its own keys and values for those tokens.
    numbers_per_token = blocks * sum(widths)
    return numbers_per_token * tokens * item_bytes


def main() -> None:
    """Estimate cache size for 4,096 tokens at two bytes per number by default."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", type=int, default=4096, help="length of one sequence"
    )
    parser.add_argument(
        "--bytes",
        type=int,
        choices=(1, 2, 4),
        default=2,
        help="bytes per stored number",
    )
    args = parser.parse_args()
    if not 1 <= args.tokens <= MAX_TOKENS:
        parser.error(f"--tokens must be between 1 and {MAX_TOKENS}")

    # Qwen2.5-7B splits a row of 3,584 numbers among 28 query heads.
    # Each head is 3,584 / 28 = 128 numbers wide. The 28 queries form
    # four groups of seven, so each block saves four keys and four values.
    # Across 28 blocks that comes to 28 x (512 + 512) = 28,672 per token.
    qwen = cache_bytes(28, kv_widths(4, 128), args.tokens, args.bytes)

    # DeepSeek-V3's compressed attention cache uses a different layout.
    # The heads derive their own content from 512 shared numbers. Another
    # 64 carry the positional part of the key. Count both vectors once per
    # block, giving 61 x (512 + 64) = 35,136 numbers per token.
    deepseek = cache_bytes(61, (512, 64), args.tokens, args.bytes)

    # At the defaults Qwen uses 28,672 x 4,096 x 2 = 234,881,024 bytes.
    # Divide by 1,048,576 to express that as 224 mebibytes (MiB).
    print(f"Qwen2.5-7B: {qwen:,} bytes ({qwen / BYTES_PER_MIB:g} MiB)")
    print(f"DeepSeek-V3: {deepseek:,} bytes ({deepseek / BYTES_PER_MIB:g} MiB)")
    # Use Qwen as the reference. The extra 50.5 MiB is 50.5 / 224, or 22.5%.
    print(f"Extra space relative to Qwen: {(deepseek - qwen) / qwen:.1%}")


if __name__ == "__main__":
    main()
