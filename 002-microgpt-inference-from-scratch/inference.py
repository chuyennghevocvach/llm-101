"""Score emma and generate names with the checkpoint trained in Chapter 003."""

import argparse
import random
from pathlib import Path

from microgpt import Weights, forward, load_model

MODEL_DIR = Path(__file__).resolve().with_name("model")


def encode(prefix: str, alphabet: str) -> list[int]:
    """Start each name with the boundary ID. For em, return [26, 4, 12]."""
    return [len(alphabet), *(alphabet.index(char) for char in prefix)]


def predict(ids: list[int], weights: Weights) -> list[float]:
    """The last row predicts what comes after the whole prefix."""
    return forward(ids, weights)[-1]


def score(name: str, alphabet: str, weights: Weights) -> float:
    """Read the probability of each supplied letter and the final stop."""
    ids = encode(name, alphabet)
    # emma gives inputs [26, 4, 12, 12, 0] and targets [4, 12, 12, 0, 26].
    # Without the final 26 we would also count longer names like emmani.
    targets = ids[1:] + [len(alphabet)]
    # Each row sees only its own input and earlier inputs, so one pass
    # gives the same answers as asking separately about e, em, emm, ...
    rows = forward(ids, weights)
    probability = 1.0
    for position, (row, target) in enumerate(zip(rows, targets, strict=True)):
        prefix = name[:position] or "<start>"
        answer = name[position] if position < len(name) else "<end>"
        # At row 2, scoring emma follows m even though i is more likely.
        probability *= row[target]
        print(f"  {prefix:8} -> {answer:5}  p={row[target]:.8f}")
    return probability


def generate(
    prefix: str,
    alphabet: str,
    weights: Weights,
    rng: random.Random | None = None,
    *,
    trace: bool = False,
) -> str:
    """Complete a prefix, optionally printing the probability of each choice.

    Default to greedy decoding. Supply an RNG to draw from the distribution.
    """
    ids = encode(prefix, alphabet)
    context = len(weights["position"])
    if len(ids) > context:
        raise ValueError(f"Use at most {context - 1} letters after the start marker.")

    while len(ids) <= context:
        row = predict(ids, weights)
        if rng is None:
            choice = row.index(max(row))
        else:
            choice = rng.choices(range(len(row)), weights=row)[0]
        if trace:
            answer = "<end>" if choice == len(alphabet) else alphabet[choice]
            print(f"  {prefix or '<start>':8} -> {answer:5}  p={row[choice]:.8f}")
        if choice == len(alphabet):
            return prefix
        ids.append(choice)
        prefix += alphabet[choice]
    # We used the last input position without drawing the end marker.
    return prefix + "..."


def main(folder: Path = MODEL_DIR) -> None:
    alphabet, weights = load_model(folder)
    print("After em")
    ids = encode("em", alphabet)
    print(f"Input IDs {ids} including the start marker")
    row = predict(ids, weights)
    print(f"Row {len(ids) - 1} of the forward pass (three of {len(row)} choices)")
    for letter in "mia":
        token = alphabet.index(letter)
        print(f"  ID {token:2}  {letter}  {row[token]:.6%}")

    for prefix in ("em", "emma"):
        print(f"Greedy from {prefix}")
        result = generate(prefix, alphabet, weights, trace=True)
        print(f"  Result: {result}")

    print("Score emma including the stop token")
    probability = score("emma", alphabet, weights)
    print(f"Probability of exactly emma: {probability:.12f}")

    print("Samples from the start marker (seed 42)")
    # Chapter 003 starts with the same seed. Resetting it inside the loop
    # would repeat the first draw sequence for every name.
    rng = random.Random(42)
    for _ in range(10):
        print(repr(generate("", alphabet, weights, rng)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=MODEL_DIR)
    main(parser.parse_args().model)
