"""Chapter 003's MicroGPT forward pass, using plain Python numbers.

The examples follow em with the bundled 1,000-step checkpoint.
"""

import json
import math
from pathlib import Path

RMS_EPSILON = 1e-5

type Vector = list[float]
type Matrix = list[Vector]
type Weights = dict[str, Matrix]


def forward(ids: list[int], weights: Weights) -> Matrix:
    """Row i predicts the next token using only positions 0 through i."""
    context = len(weights["position"])
    if not 1 <= len(ids) <= context:
        raise ValueError(f"Expected 1 to {context} input tokens.")
    if any(not 0 <= token < len(weights["token"]) for token in ids):
        raise ValueError("Unknown token ID.")

    keys: Matrix = []
    values: Matrix = []
    predictions: Matrix = []
    for position, token in enumerate(ids):
        # Both m's in emma use token row 12. For the first m at position 2,
        # start[0] is about 0.295861 + (-0.517469) = -0.221608.
        start = add(weights["token"][token], weights["position"][position])

        # Attention reads a normalized copy. Add its update to the original
        # row. Using the unrounded entries gives hidden[0] near -0.757026.
        update = attention(normalize(start), weights, keys, values)
        hidden = add(start, update)

        # Each position gets a second update. Expand 8 numbers to 16,
        # set negative entries to zero (ReLU), then shrink back to 8.
        wide = linear(weights["expand"], normalize(hidden))
        change = linear(weights["shrink"], [max(0.0, x) for x in wide])
        final = add(hidden, change)

        # For [26, 4, 12], row 2 predicts what follows em.
        # Column 8 is i (25.07%) and column 12 is another m (1.51%).
        scores = linear(weights["output"], normalize(final))
        predictions.append(softmax(scores))
    return predictions


def attention(vector: Vector, weights: Weights, keys: Matrix, values: Matrix) -> Vector:
    """Mix information from the current token and earlier tokens."""
    query = linear(weights["query"], vector)
    # Add this position before scoring so the m can attend to itself.
    keys.append(linear(weights["key"], vector))
    values.append(linear(weights["value"], vector))

    # At the m in em, the three matches are with start, e and m.
    # Softmax here weighs input positions. The output softmax weighs
    # possible next tokens, including the option to stop.
    scale = 1 / math.sqrt(len(query))
    scores = [dot(query, key) * scale for key in keys]
    shares = softmax(scores)

    # For em, the first column mixes three values. The e contributes
    # about 0.07544 * 0.25088 = 0.01893 to the sum of 0.03976.
    columns = zip(*values, strict=True)
    mixture = [dot(shares, list(column)) for column in columns]
    return linear(weights["project"], mixture)


def add(left: Vector, right: Vector) -> Vector:
    return [x + y for x, y in zip(left, right, strict=True)]


def linear(matrix: Matrix, vector: Vector) -> Vector:
    """One dot product per row. The output table gives 27 scores from 8 numbers."""
    return [dot(row, vector) for row in matrix]


def normalize(vector: Vector) -> Vector:
    """Multiply by the reciprocal of the root mean square, with a small offset."""
    mean_square = dot(vector, vector) / len(vector)
    scale = (mean_square + RMS_EPSILON) ** -0.5
    return [x * scale for x in vector]


def softmax(scores: Vector) -> Vector:
    """Turn scores into shares. Shifting the largest score to zero avoids overflow."""
    peak = max(scores)
    terms = [math.exp(score - peak) for score in scores]
    inverse_sum = sum(terms) ** -1
    return [term * inverse_sum for term in terms]


def dot(left: Vector, right: Vector) -> float:
    """For [1, 2] and [5, 6], the result is 1*5 + 2*6 = 17."""
    return sum(x * y for x, y in zip(left, right, strict=True))


def matrix_shapes(
    size: int, width: int, hidden: int, context: int
) -> dict[str, tuple[int, int]]:
    """Expected rows and columns for the nine matrices in weights.json."""
    # expand has 16 rows of 8 weights. One dot product per row turns 8
    # inputs into 16 outputs. shrink maps 16 back to 8.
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


def load_model(folder: Path) -> tuple[str, Weights]:
    """Read one model directory. Check IDs and matrix sizes before predicting."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    # The forward pass above runs one block with one attention head.
    # A checkpoint with two heads would need different attention code.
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
    weights = json.loads((folder / "weights.json").read_text(encoding="utf-8"))
    if not isinstance(weights, dict) or weights.keys() != shapes.keys():
        raise ValueError("Expected the nine MicroGPT matrices in weights.json.")

    # Catch a mismatched checkpoint here. For example, a context length
    # of 16 requires 16 position rows, each with 8 numbers in our model.
    for name, (rows, columns) in shapes.items():
        matrix = weights[name]
        if not isinstance(matrix, list) or len(matrix) != rows:
            raise ValueError(f"Expected {rows} rows in {name}.")
        for row in matrix:
            if not isinstance(row, list) or len(row) != columns:
                raise ValueError(f"Expected {columns} columns in {name}.")
            if any(type(x) not in (float, int) or not math.isfinite(x) for x in row):
                raise ValueError(f"Expected finite weights in {name}.")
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
