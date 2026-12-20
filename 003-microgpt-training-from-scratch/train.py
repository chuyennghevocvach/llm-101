"""Train the red kite MicroGPT from the four stories and trace the first update."""

import math
import random
from pathlib import Path

from microgpt import Value, Vector, Weights, forward, load_model, matrix_shapes, save_model

HERE = Path(__file__).resolve().parent
WIDTH = 8
CONTEXT = 48
EPOCHS = 30


def initialize(size: int, rng: random.Random) -> Weights:
    """Draw in matrix order so that seed 42 reproduces the reference model."""
    shapes = matrix_shapes(size, WIDTH, 2 * WIDTH, CONTEXT)
    return {
        name: [
            [Value(rng.gauss(0, 0.1)) for _ in range(columns)]
            for _ in range(rows)
        ]
        for name, (rows, columns) in shapes.items()
    }


def story_loss(story: str, alphabet: str, weights: Weights) -> Value:
    """Use the next character as the target at every position."""
    ids = [alphabet.index(char) for char in story]
    targets = ids[1:] + [len(alphabet)]
    predictions = forward(ids, weights)
    losses = [
        row[target].loss()
        for row, target in zip(predictions, targets, strict=True)
    ]
    return sum(losses, Value(0)) * Value(1 / len(ids))


class Adam:
    """Keep two running averages for each weight across stories and epochs."""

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
        """Apply one story's gradients, then clear them for the next story."""
        self.step += 1
        for i, param in enumerate(self.params):
            g = param.grad
            self.first[i] = 0.9 * self.first[i] + 0.1 * g
            self.second[i] = 0.99 * self.second[i] + 0.01 * g**2
            direction = self.first[i] / (1 - 0.9**self.step)
            magnitude = math.sqrt(self.second[i] / (1 - 0.99**self.step))
            param.data -= 0.02 * direction / (magnitude + 1e-8)
            param.grad = 0.0


def report(epoch: int, stories: list[str], alphabet: str, weights: Weights) -> None:
    """Evaluate all stories at the same weights, giving each story equal weight."""
    losses = [story_loss(s, alphabet, weights).data for s in stories]
    print(f"Epoch {epoch:2}  mean loss {sum(losses) / len(losses):.6f}")


def trace(story: str, alphabet: str, weights: Weights) -> None:
    """Show the next two targets after the first period and the stop decision."""
    ids = [alphabet.index(c) for c in story]
    rows = forward(ids, weights)
    start = story.index(".")
    targets = ids[1:] + [len(alphabet)]
    for i in (start, start + 1, len(ids) - 1):
        target = story[i + 1] if i + 1 < len(ids) else "<end>"
        probability = rows[i][targets[i]]
        print(
            f"Row {i}  {target!r}  p={probability.data:.8f}  "
            f"loss={probability.loss().data:.6f}"
        )
    print(f"First story loss {story_loss(story, alphabet, weights).data:.6f}")


def train(stories: list[str], alphabet: str) -> Weights:
    """Initialize once, then visit every story in file order each epoch."""
    weights = initialize(len(alphabet) + 1, random.Random(42))
    adam = Adam(weights)
    print(f"{len(adam.params)} parameters in {len(weights)} matrices")
    report(0, stories, alphabet, weights)
    period = None
    if "." in stories[0][:-2]:
        period = weights["token"][alphabet.index(".")][0]
        print(f"Initial period weight {period.data:.9f}")
        trace(stories[0], alphabet, weights)
        # Estimate the slope independently, restoring the exact weight before training.
        original = period.data
        for change in (-0.0001, 0.0001):
            period.data = original + change
            nearby = story_loss(stories[0], alphabet, weights)
            print(f"Change {change:+.4f}  first story loss {nearby.data:.12f}")
        period.data = original

    for epoch in range(1, EPOCHS + 1):
        for story in stories:
            loss = story_loss(story, alphabet, weights)
            loss.backward()
            if period is not None and adam.step == 0:
                print(f"Period gradient {period.grad:.9f}")
            adam.update()
            if period is not None and adam.step == 1:
                print(f"After step 1  period weight {period.data:.9f}")
                trace(story, alphabet, weights)
        if epoch in (1, 10, EPOCHS):
            report(epoch, stories, alphabet, weights)
    print(f"{adam.step} updates")
    return weights


def main() -> None:
    """Read only the stories to train. Replace this lesson's checkpoint and reopen it."""
    stories = (HERE / "stories.txt").read_text(encoding="utf-8").splitlines()
    if not stories or any(not line or len(line) > CONTEXT for line in stories):
        raise ValueError(f"Use one story of 1 to {CONTEXT} characters per line.")
    alphabet = "".join(sorted(set("".join(stories))))
    weights = train(stories, alphabet)
    folder = HERE / "model"
    save_model(folder, alphabet, weights)
    saved_alphabet, saved_weights = load_model(folder)
    if "." in saved_alphabet:
        period_id = saved_alphabet.index(".")
        value = saved_weights["token"][period_id][0].data
        print(f"Saved period weight {value:.9f}")


if __name__ == "__main__":
    main()
