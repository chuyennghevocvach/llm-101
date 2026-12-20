"""MicroGPT for training, inspired by Andrej Karpathy's MicroGPT.

Each Value stores a number and its local derivatives. For example, if the
same letter appears twice, both positions contribute to its embedding gradient.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RMS_EPSILON = 1e-5

type Vector = list[Value]
type Matrix = list[Vector]
type Weights = dict[str, Matrix]


def forward(ids: list[int], weights: Weights) -> Matrix:
    """Row i predicts the next token using positions 0 through i."""
    context = len(weights["position"])
    if not 1 <= len(ids) <= context:
        raise ValueError(f"Expected 1 to {context} input tokens.")

    keys: Matrix = []
    values: Matrix = []
    predictions: Matrix = []
    for position, token in enumerate(ids):
        # Both m's in emma use the same Value objects in token row 12.
        # The position rows differ, so the two inputs can get different slopes.
        start = add(weights["token"][token], weights["position"][position])

        # Attention reads a normalized copy. Add its update to the original.
        update = attention(normalize(start), weights, keys, values)
        hidden = add(start, update)

        # Feed-forward step: 8 numbers -> 16 -> 8.
        wide = linear(weights["expand"], normalize(hidden))
        change = linear(weights["shrink"], [x.relu() for x in wide])
        final = add(hidden, change)

        scores = linear(weights["output"], normalize(final))
        predictions.append(softmax(scores))
    return predictions


def attention(vector: Vector, weights: Weights, keys: Matrix, values: Matrix) -> Vector:
    """Mix information from the current token and its predecessors."""
    # At position 2 the visible tokens are start, e and m. Appending one
    # key and value at a time keeps the next m out of this prediction.
    query = linear(weights["query"], vector)
    keys.append(linear(weights["key"], vector))
    values.append(linear(weights["value"], vector))

    scale = Value(1 / math.sqrt(len(query)))
    scores = [dot(query, key) * scale for key in keys]
    shares = softmax(scores)

    # Attention shares divide weight among visible input positions.
    # The final softmax divides probability among 27 possible next tokens.
    columns = zip(*values, strict=True)
    mixture = [dot(shares, list(column)) for column in columns]
    return linear(weights["project"], mixture)


def add(left: Vector, right: Vector) -> Vector:
    return [x + y for x, y in zip(left, right, strict=True)]


def linear(matrix: Matrix, vector: Vector) -> Vector:
    """One score per row. The output table gives 27 scores from 8 numbers."""
    return [dot(row, vector) for row in matrix]


def normalize(vector: Vector) -> Vector:
    """Divide by the root mean square, with a small offset to avoid zero."""
    mean_square = dot(vector, vector) * Value(1 / len(vector))
    scale = (mean_square + Value(RMS_EPSILON)).power(-0.5)
    return [x * scale for x in vector]


def softmax(scores: Vector) -> Vector:
    """Turn scores into shares. Shifting the largest score to zero avoids overflow."""
    shift = Value(-max(score.data for score in scores))
    terms = [(score + shift).exp() for score in scores]
    inverse_sum = sum(terms, Value(0)).power(-1)
    return [term * inverse_sum for term in terms]


def dot(left: Vector, right: Vector) -> Value:
    """For [1, 2] and [5, 6], the result is 1*5 + 2*6 = 17."""
    pairs = list(zip(left, right, strict=True))
    total = sum(x.data * y.data for x, y in pairs)
    # In each product x*y, the slope for x is y and the slope for y is x.
    slopes = [(x, y.data) for x, y in pairs]
    slopes.extend((y, x.data) for x, y in pairs)
    return Value(total, *slopes)


class Value:
    """A number with a record of how it was computed.

    data is the result. Each (parent, slope) records how that result changes
    with one input. During backward(), grad collects the effect on the loss
    through every use of this number.
    """

    data: float
    grad: float
    parents: tuple[tuple[Value, float], ...]

    __slots__ = ("data", "grad", "parents")

    def __init__(self, data: float, *parents: tuple[Value, float]) -> None:
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other: Value) -> Value:
        return Value(self.data + other.data, (self, 1.0), (other, 1.0))

    def __mul__(self, other: Value) -> Value:
        return Value(self.data * other.data, (self, other.data), (other, self.data))

    def power(self, exponent: float) -> Value:
        """Use negative powers for reciprocals and inverse square roots."""
        return Value(
            self.data**exponent, (self, exponent * self.data ** (exponent - 1))
        )

    def exp(self) -> Value:
        """The slope of exp(x) is exp(x) itself."""
        result = math.exp(self.data)
        return Value(result, (self, result))

    def relu(self) -> Value:
        """Keep positive inputs and set negative ones to zero."""
        return Value(max(0.0, self.data), (self, float(self.data > 0)))

    def loss(self) -> Value:
        """Penalize a low probability for the actual next token, including stop."""
        # If the target gets p, its penalty is -log(p) with slope -1/p.
        # A small p makes the penalty more sensitive to the same change in p.
        return Value(-math.log(self.data), (self, -1.0 / self.data))

    def backward(self) -> None:
        """Collect all uses of each number before passing its gradient back."""
        seen: set[Value] = set()
        order: list[Value] = []

        def visit(node: Value) -> None:
            if node not in seen:
                seen.add(node)
                for parent, _ in node.parents:
                    visit(parent)
                order.append(node)

        visit(self)
        # The loss changes one for one with itself. Visit each operation
        # before its inputs so all paths have contributed when we reach them.
        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.parents:
                # The chain rule multiplies slopes along a path. += adds
                # paths together, including both uses of the m embedding.
                parent.grad += node.grad * slope


def matrix_shapes(
    size: int, width: int, hidden: int, context: int
) -> dict[str, tuple[int, int]]:
    """Initialization and checkpoint validation use the same nine matrices."""
    return {
        "token": (size, width),
        "position": (context, width),
        "query": (width, width),
        "key": (width, width),
        "value": (width, width),
        "project": (width, width),
        "expand": (hidden, width),
        "shrink": (width, hidden),
        "output": (size, width),
    }


def save_model(folder: Path, alphabet: str, weights: Weights) -> None:
    """Write the architecture, character IDs and learned numbers without gradients."""
    numbers = {
        name: [[p.data for p in row] for row in matrix]
        for name, matrix in weights.items()
    }
    config = {
        "architecture": "microgpt",
        "num_layers": 1,
        "num_heads": 1,
        "embedding_dim": len(weights["token"][0]),
        "hidden_dim": len(weights["expand"]),
        "context_length": len(weights["position"]),
        "vocab_size": len(alphabet) + 1,
        "activation": "relu",
        "rms_norm_epsilon": RMS_EPSILON,
    }
    tokenizer = {
        "type": "character",
        "token_to_id": {char: i for i, char in enumerate(alphabet)},
        "bos_token_id": len(alphabet),
        "eos_token_id": len(alphabet),
    }
    folder.mkdir(exist_ok=True)
    for name, data in (("config", config), ("tokenizer", tokenizer), ("weights", numbers)):
        (folder / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def load_model(folder: Path) -> tuple[str, Weights]:
    """Read one model directory. Check IDs and matrix sizes before predicting."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    if not isinstance(config, dict) or not (
        config.get("architecture") == "microgpt"
        and config.get("num_layers") == config.get("num_heads") == 1
        and config.get("activation") == "relu"
        and config.get("rms_norm_epsilon") == RMS_EPSILON
    ):
        raise ValueError("Unsupported MicroGPT configuration.")
    for field in ("embedding_dim", "hidden_dim", "context_length", "vocab_size"):
        if type(config.get(field)) is not int or config[field] < 1:
            raise ValueError(f"Invalid {field} in config.json.")

    size = config["vocab_size"]
    alphabet = read_alphabet(folder / "tokenizer.json", size)
    shapes = matrix_shapes(
        size, config["embedding_dim"], config["hidden_dim"], config["context_length"]
    )
    numbers = json.loads((folder / "weights.json").read_text(encoding="utf-8"))
    if not isinstance(numbers, dict) or numbers.keys() != shapes.keys():
        raise ValueError("Expected the nine MicroGPT matrices in weights.json.")

    weights: Weights = {}
    for name, (rows, columns) in shapes.items():
        matrix = numbers[name]
        if not isinstance(matrix, list) or len(matrix) != rows:
            raise ValueError(f"Expected {rows} rows in {name}.")
        weights[name] = []
        for row in matrix:
            if not isinstance(row, list) or len(row) != columns:
                raise ValueError(f"Expected {columns} columns in {name}.")
            if any(type(x) not in (float, int) or not math.isfinite(x) for x in row):
                raise ValueError(f"Expected finite weights in {name}.")
            weights[name].append([Value(x) for x in row])
    return alphabet, weights


def read_alphabet(path: Path, size: int) -> str:
    """Rebuild the alphabet in ID order. The last ID starts and ends a name."""
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tokenizer, dict) or tokenizer.get("type") != "character":
        raise ValueError("Expected a character tokenizer.")
    ids = tokenizer.get("token_to_id")
    if not isinstance(ids, dict) or not ids or len(ids) != size - 1:
        raise ValueError("Expected one ID per character plus the end marker.")
    end = tokenizer.get("eos_token_id")
    if type(end) is not int or end != len(ids):
        raise ValueError("Expected the end marker after the last character.")

    if type(tokenizer.get("bos_token_id")) is not int or tokenizer["bos_token_id"] != end:
        raise ValueError("Expected one shared start and end marker.")

    alphabet = [""] * len(ids)
    for char, index in ids.items():
        if len(char) != 1 or type(index) is not int or not 0 <= index < len(ids):
            raise ValueError("Expected one valid integer ID per character.")
        if alphabet[index]:
            raise ValueError(f"Duplicate character ID {index}.")
        alphabet[index] = char
    return "".join(alphabet)
