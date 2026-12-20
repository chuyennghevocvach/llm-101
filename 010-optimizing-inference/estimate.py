"""Lesson 010. Estimate time and cache space without loading a model."""

# Medians for Q8_0 on the M4. The first prediction comes from the prompt.
FIRST_TOKEN_MS = 287.701
DECODE_STEPS_PER_SECOND = 176.982

# Try 1 output token, twice the decode rate, or 1,024 reserved positions.
OUTPUT_TOKENS = 32
SPEED_FACTOR = 1.0
RESERVED_POSITIONS = 512


def estimate_ms(output_tokens: int, speed_factor: float) -> float:
    """Assume full output, no stop marker and a constant decode rate."""
    if output_tokens < 1 or speed_factor <= 0:
        raise ValueError("Use at least one output token and a positive speed factor.")

    # For 32 tokens, only the last 31 need a decode step.
    steps = output_tokens - 1
    seconds = steps / (DECODE_STEPS_PER_SECOND * speed_factor)
    return FIRST_TOKEN_MS + 1000 * seconds


def cache_mib(positions: int, kv_heads: int) -> float:
    """Count just the two FP32 cache arrays for one sequence."""
    if positions < 1 or kv_heads < 1:
        raise ValueError("Positions and KV heads must both be positive.")

    # Each of 30 layers stores a key and a value of 64 numbers per KV head.
    # With 3 heads and 4 bytes per number, one position takes 46,080 bytes.
    bytes_per_position = 30 * kv_heads * 2 * 64 * 4
    return positions * bytes_per_position / (1024 * 1024)


if __name__ == "__main__":
    print(f"Estimated time: {estimate_ms(OUTPUT_TOKENS, SPEED_FACTOR):.1f} ms")
    print(f"Allocated cache: {cache_mib(RESERVED_POSITIONS, 3):.1f} MiB")
    print(f"With 9 KV heads instead: {cache_mib(RESERVED_POSITIONS, 9):.1f} MiB")
