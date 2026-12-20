"""Estimate attention cache storage for one sequence in lesson 006."""

from argparse import ArgumentParser

BYTES_PER_MIB = 1024 * 1024
MAX_TOKENS = 131_072


def cache_bytes(
    blocks: int, widths: tuple[int, int], tokens: int, item_bytes: int
) -> int:
    """Count the bytes in two stored vectors across all positions and blocks."""
    # Qwen saves four 128-number keys and four values of the same width.
    # DeepSeek stores 512 compressed numbers and 64 for position, just once.
    numbers_per_token = blocks * sum(widths)
    return numbers_per_token * tokens * item_bytes


def main() -> None:
    """Print the two estimates using section 7's assumptions by default."""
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

    qwen = cache_bytes(28, (4 * 128, 4 * 128), args.tokens, args.bytes)
    deepseek = cache_bytes(61, (512, 64), args.tokens, args.bytes)

    # Compare against Qwen's budget. At 4,096 tokens the shortfall is 50.5 MiB.
    print(f"Qwen2.5-7B: {qwen:,} bytes ({qwen / BYTES_PER_MIB:g} MiB)")
    print(f"DeepSeek-V3: {deepseek:,} bytes ({deepseek / BYTES_PER_MIB:g} MiB)")
    print(f"Extra space relative to Qwen: {(deepseek - qwen) / qwen:.1%}")


if __name__ == "__main__":
    main()
