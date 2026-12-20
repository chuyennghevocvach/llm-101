"""Train a character model on Karpathy's makemore names.txt."""

import argparse
import math
import random
from pathlib import Path
from string import ascii_lowercase

from microgpt import Value, Vector, Weights, forward, load_model, matrix_shapes, save_model

HERE = Path(__file__).resolve().parent
WIDTH = 8
CONTEXT = 16
BOUNDARY = len(ascii_lowercase)
DEFAULT_STEPS = 1000


def read_names(path: Path) -> list[str]:
    """Keep the source order and frequency, including repeated spellings."""
    names = path.read_text(encoding="utf-8").splitlines()
    if not names:
        raise ValueError("Expected one name per line.")
    for line, name in enumerate(names, 1):
        if not 1 <= len(name) < CONTEXT or any(c not in ascii_lowercase for c in name):
            raise ValueError(f"Line {line}: expected 1 to {CONTEXT - 1} lowercase letters.")
    return names


def split_names(names: list[str], steps: int) -> tuple[list[str], list[str]]:
    """Keep the first line for the walkthrough. Shuffle the rest once."""
    if not 1 <= steps <= len(names):
        raise ValueError(f"Choose between 1 and {len(names)} updates.")
    rest = names[1:]
    random.Random(42).shuffle(rest)
    training = [names[0], *rest[:steps - 1]]
    # Two rows can spell the same name. Hold out whole spellings so a
    # second copy of a training name cannot count as an unseen example.
    seen = set(training)
    held_out = []
    for name in rest[steps - 1:]:
        if name not in seen:
            held_out.append(name)
            seen.add(name)
            if len(held_out) == 128:
                break
    return training, held_out


def tokens(name: str) -> list[int]:
    """For emma, return [26, 4, 12, 12, 0, 26]."""
    return [BOUNDARY, *(ascii_lowercase.index(c) for c in name), BOUNDARY]


def name_loss(name: str, weights: Weights) -> Value:
    """Return the mean negative log probability of the next tokens."""
    ids = tokens(name)
    # Shift the same list by one place to get the answers for emma.
    # Input   ids[:-1]   26   4  12  12   0
    # Target  ids[1:]     4  12  12   0  26
    # Row 2 sees "em". Read column 12 for the second m, even if i wins.
    rows = forward(ids[:-1], weights)
    losses = [row[target].loss() for row, target in zip(rows, ids[1:], strict=True)]
    # For emma the fifth penalty is for stopping. Dividing by five gives
    # each prediction an equal share of this name's loss.
    return sum(losses, Value(0)) * Value(1 / len(losses))


def initialize() -> Weights:
    """Start from the same random weights on each run."""
    rng = random.Random(42)
    shapes = matrix_shapes(BOUNDARY + 1, WIDTH, 2 * WIDTH, CONTEXT)
    return {
        name: [
            [Value(rng.gauss(0, 0.1)) for _ in range(columns)]
            for _ in range(rows)
        ]
        for name, (rows, columns) in shapes.items()
    }


class Adam:
    """Keep two running averages for each weight across names."""

    params: Vector
    first: list[float]
    second: list[float]
    step: int

    def __init__(self, weights: Weights) -> None:
        self.params = [p for matrix in weights.values() for row in matrix for p in row]
        self.first = [0.0] * len(self.params)
        self.second = [0.0] * len(self.params)
        self.step = 0

    def update(self) -> None:
        """Apply one name's gradients, then clear them for the next name."""
        self.step += 1
        for i, param in enumerate(self.params):
            g = param.grad
            # Opposite slopes can cancel in the first average. Squaring
            # them in the second keeps a measure of their typical size.
            self.first[i] = 0.9 * self.first[i] + 0.1 * g
            self.second[i] = 0.99 * self.second[i] + 0.01 * g**2
            # Both averages started at zero. On step 1, dividing by
            # 1 - 0.9 and 1 - 0.99 recovers g and g**2, respectively.
            direction = self.first[i] / (1 - 0.9**self.step)
            magnitude = math.sqrt(self.second[i] / (1 - 0.99**self.step))
            # For the first entry of m, g is about -0.372 on step 1.
            # Subtracting a negative step raises the weight by about 0.02.
            param.data -= 0.02 * direction / (magnitude + 1e-8)
            param.grad = 0.0


def trace(name: str, weights: Weights) -> None:
    """Read the probabilities of the letters on the page, including the stop."""
    ids = tokens(name)
    rows = forward(ids[:-1], weights)
    for i, (row, target) in enumerate(zip(rows, ids[1:], strict=True)):
        symbol = ascii_lowercase[target] if target != BOUNDARY else "<end>"
        p = row[target]
        print(f"  {name[:i] or '<start>':8} -> {symbol:5}  p={p.data:.8f}  loss={p.loss().data:.6f}")
    print(f"  Mean loss {name_loss(name, weights).data:.9f}")


def sample(weights: Weights, rng: random.Random) -> str:
    """Sample until the model selects the boundary, or mark a context cutoff."""
    ids = [BOUNDARY]
    for _ in range(CONTEXT):
        row = forward(ids, weights)[-1]
        choice = rng.choices(range(len(row)), weights=[p.data for p in row])[0]
        if choice == BOUNDARY:
            return "".join(ascii_lowercase[i] for i in ids[1:])
        ids.append(choice)
    return "".join(ascii_lowercase[i] for i in ids[1:]) + "..."


def train(training: list[str], held_out: list[str]) -> Weights:
    """Make one update per name. Held-out names only measure progress."""
    weights = initialize()
    adam = Adam(weights)
    print(f"{len(adam.params)} parameters, {BOUNDARY + 1} tokens, {CONTEXT} positions")
    print(f"{len(training)} training rows, {len(set(training))} distinct training names")
    first = training[0]
    ids = tokens(first)
    print(f"Before step 1: {first}")
    print(f"  Input IDs  {ids[:-1]}")
    print(f"  Target IDs {ids[1:]}")
    trace(first, weights)
    if held_out:
        before = sum(name_loss(n, weights).data for n in held_out) / len(held_out)
        print(f"Held out ({len(held_out)} names), before: {before:.6f}")
    # In emma, watch the first number of the embedding shared by both m's.
    letter = first[1] if len(first) > 1 else first[0]
    weight = weights["token"][ascii_lowercase.index(letter)][0]
    total = 0.0
    for step, name in enumerate(training, 1):
        loss = name_loss(name, weights)
        total += loss.data
        # backward() fills .grad while the weights are still unchanged.
        # Adam needs these slopes once and then resets them for the next name.
        loss.backward()
        if step == 1:
            print(f"First {letter} embedding entry: {weight.data:.9f}")
            # Each input is token + position. Both summands get the same
            # slope here. Each position is unique, so its gradient isolates
            # that occurrence's contribution to the shared token gradient.
            for i, char in enumerate(name, 1):
                if char == letter:
                    print(f"  Position {i} contribution {weights['position'][i][0].grad:+.9f}")
            print(f"  Gradient {weight.grad:+.9f}")
        adam.update()
        if step == 1:
            print(f"  Updated weight {weight.data:.9f}")
            print(f"After step 1: {first}")
            trace(first, weights)
        if step % 100 == 0 or step == len(training):
            count = (step - 1) % 100 + 1
            print(f"Step {step:5}  last {count} names, mean training loss {total / count:.6f}")
            total = 0.0
    if held_out:
        after = sum(name_loss(n, weights).data for n in held_out) / len(held_out)
        print(f"Held out ({len(held_out)} names), after: {after:.6f}")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, default=DEFAULT_STEPS,
        help="Number of name rows to train on (default: 1000).",
    )
    args = parser.parse_args()
    names = read_names(HERE / "names.txt")
    print(f"{len(names)} rows in names.txt, {len(set(names))} distinct names")
    try:
        training, held_out = split_names(names, args.steps)
    except ValueError as error:
        parser.error(str(error))
    weights = train(training, held_out)
    folder = HERE / "model"
    save_model(folder, ascii_lowercase, weights)
    _, saved = load_model(folder)
    # Revisit the first name with the same checkpoint Chapter 002 can load.
    # This is a read-only prediction, so it adds no training step.
    print(f"Reloaded after step {len(training)}: {training[0]}")
    trace(training[0], saved)

    # Start a fresh stream for sampling. Reuse it across all ten names.
    rng = random.Random(42)
    print("Samples from the reloaded model")
    for _ in range(10):
        print(repr(sample(saved, rng)))


if __name__ == "__main__":
    main()
