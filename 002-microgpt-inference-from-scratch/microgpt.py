"""MicroGPT for inference, inspired by Andrej Karpathy's MicroGPT.

Start with forward(). For "The red kite was stuck in a tree. " it returns
34 rows of 20 probabilities. The last row predicts the character after the space.
"""

import json
import math
from pathlib import Path

RMS_EPSILON = 1e-5

# The examples below use the supplied red kite model. We round only for display.
# weights["token"] is a matrix (20 rows). Row 0 is a vector (8 numbers)
# for the space character. weights["token"][0][0] is its first number.
type Vector = list[float]
type Matrix = list[Vector]
type Weights = dict[str, Matrix]


def forward(ids: list[int], weights: Weights) -> Matrix:
    """Row i predicts the next character using positions 0 through i."""
    context = len(weights["position"])
    if not 1 <= len(ids) <= context:
        raise ValueError(f"Expected 1 to {context} input characters.")

    # Start fresh for each prompt. As we read "The", the list of
    # keys grows from [key_T] to [key_T, key_h] to [key_T, key_h, key_e].
    # This way the prediction at T cannot use information from h or e.
    keys: Matrix = []
    values: Matrix = []
    predictions: Matrix = []
    for position, token in enumerate(ids):
        # Follow the space after "tree." (ID 0, position 33, counting from 0).
        # Add the two rows one pair at a time. For the first pair we get
        # -0.0144225 + 0.2115756, about 0.19715.
        # The space after "The" uses the same ID but position 3 gives -0.1260.
        start = add(weights["token"][token], weights["position"][position])

        # Attention reads a scaled copy of start. Its first number is 0.55923.
        # Add the update back to the original (a residual connection).
        # hidden[0] is about 0.19715 + 0.01472 = 0.21187.
        update = attention(normalize(start), weights, keys, values)
        hidden = add(start, update)

        # The feed-forward step works on this position alone. Expand 8
        # numbers to 16. ReLU sets each negative number to zero with max(0, x).
        # For example, [0.029, -0.817, ...] becomes [0.029, 0, ...].
        wide = linear(weights["expand"], normalize(hidden))
        change = linear(weights["shrink"], [max(0.0, x) for x in wide])

        # The shrink matrix brings us back to 8 numbers, so we can add again.
        # final[0] is about 0.21187 + 0.01429 = 0.22616.
        final = add(hidden, change)

        # Each row of weights["output"] stands for one next ID. After the space,
        # row 2 (M) scores 5.47371 and row 3 (T) scores 5.45688.
        scores = linear(weights["output"], normalize(final))
        predictions.append(softmax(scores))

    # predictions[32][0] gives the chance of a space after "tree." (98.83%).
    # predictions[33][2] gives the chance of M after "tree. " (46.03%).
    return predictions


def attention(vector: Vector, weights: Weights, keys: Matrix, values: Matrix) -> Vector:
    """Mix information from the current character and its predecessors."""
    # Compare the space's query with each key using a dot product.
    # The key determines the match. The value holds the information to mix in.
    # Append before scoring so the space can also attend to itself.
    query = linear(weights["query"], vector)
    keys.append(linear(weights["key"], vector))
    values.append(linear(weights["value"], vector))

    # For the period at position 32, the dot product is about -0.435505.
    # Divide by sqrt(8), the square root of the query length, to get -0.15397.
    # Softmax compares all 34 scores and gives the period a 2.493% share.
    scale = 1 / math.sqrt(len(query))
    scores = [dot(query, key) * scale for key in keys]
    shares = softmax(scores)

    # zip(*values) groups the first numbers together, then the second, etc.
    # For the first column, the period contributes 0.02493 * -0.3012,
    # about -0.00751. All 34 contributions add up to about 0.07292.
    columns = zip(*values, strict=True)
    mixture = [dot(shares, list(column)) for column in columns]

    # The project matrix mixes those 8 numbers. It gives update[0] = 0.01472.
    return linear(weights["project"], mixture)


def add(left: Vector, right: Vector) -> Vector:
    # add([1, 2], [5, 6]) returns [6, 8]. strict=True catches
    # a missing partner instead of silently discarding the extra number.
    return [x + y for x, y in zip(left, right, strict=True)]


def linear(matrix: Matrix, vector: Vector) -> Vector:
    """One score per row. The output table gives 20 scores from 8 numbers."""
    # For M, the first product is about 0.65069 * 0.61971 = 0.40324.
    # The other seven products add about 5.07047, giving a score of 5.47371.
    return [dot(row, vector) for row in matrix]


def normalize(vector: Vector) -> Vector:
    """Divide by the root mean square, with a small offset to avoid zero."""
    # dot(vector, vector) sums the squares. Use all 8 numbers to find
    # one divisor, then divide each number by it. For the final space vector,
    # the first number becomes 0.226161 / 0.364947, about 0.61971.
    mean_square = dot(vector, vector) / len(vector)
    divisor = math.sqrt(mean_square + RMS_EPSILON)
    return [x / divisor for x in vector]


def softmax(scores: Vector) -> Vector:
    """Turn scores into shares. Shifting the largest score to zero avoids overflow."""
    # For the output scores, M is highest, so its term is exp(0) = 1.
    # T gets exp(5.45688 - 5.47371), about 0.98331. All 20 terms sum
    # to about 2.17236. Dividing gives M 46.03% and T 45.26%.
    peak = max(scores)
    terms = [math.exp(score - peak) for score in scores]
    total = sum(terms)
    return [term / total for term in terms]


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
    # of 48 requires 48 position rows, each with 8 numbers in our model.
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
    """Rebuild the alphabet in ID order. The last ID means stop."""
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tokenizer, dict) or tokenizer.get("type") != "character":
        raise ValueError("Expected a character tokenizer.")
    ids = tokenizer.get("token_to_id")
    if not isinstance(ids, dict) or not ids or len(ids) != size - 1:
        raise ValueError("Expected one ID per character plus the end marker.")
    end = tokenizer.get("eos_token_id")
    if type(end) is not int or end != len(ids):
        raise ValueError("Expected the end marker after the last character.")

    # Use the saved IDs even if the JSON lists T before M. Placing M at 2
    # and T at 3 gives " .MT..." in ID order. ID 19 means stop, so it has
    # no character in this string.
    alphabet = [""] * len(ids)
    for char, index in ids.items():
        if len(char) != 1 or type(index) is not int or not 0 <= index < len(ids):
            raise ValueError("Expected one valid integer ID per character.")
        if alphabet[index]:
            raise ValueError(f"Duplicate character ID {index}.")
        alphabet[index] = char
    return "".join(alphabet)
