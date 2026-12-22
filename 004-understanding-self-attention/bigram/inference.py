"""Complete a word using one saved table and the settings in request.json."""

import json
import random
from pathlib import Path


def generate(
    chars: str, rows: list[list[float]], prompt: str, seed: int, limit: int
) -> dict[str, str | list[int]]:
    """Sample up to limit IDs, including the stop ID if one is drawn.

    Keep the prompt for display. Only its final letter selects the first row.
    """
    if any(ch == "." or ch not in chars for ch in prompt):
        raise ValueError("Use letters from the vocabulary or an empty prompt.")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer.")

    # In ".abcrt", both "ba" and "ca" end at ID 1. Even a perfect copy
    # of the counts cannot tell these prompts apart once we select row 1.
    # An empty prompt uses the boundary row to pick a starting letter.
    current = chars.index(prompt[-1]) if prompt else 0
    # Restart the sequence of draws for each request. Changing the seed
    # can change the word without changing any of the odds.
    rng = random.Random(seed)
    new_ids = []
    reason = "max_new_tokens"
    for _ in range(limit):
        # choices accepts relative weights. For "a", [0, 0, 0, 0, 1, 2]
        # gives r one chance in three and t two. With seed 0 the first
        # draw gives [5]. Use its only item as the next row index.
        weights = rows[current]
        current = rng.choices(range(len(chars)), weights=weights, k=1)[0]
        new_ids.append(current)
        # Row 5 in counts.json can only pick 0. Count this stop as a
        # draw, so a limit of one ends "bat" before we can draw the stop.
        if current == 0:
            reason = "end_of_word"
            break

    # [5, 0] means "t" followed by stop. Only the "t" goes into the word.
    completion = "".join(chars[i] for i in new_ids if i != 0)
    return {
        "new_ids": new_ids,
        "completion": completion,
        "full_text": prompt + completion,
        "finish_reason": reason,
    }


def main() -> None:
    """Load request.json, print the completed word and replace response.json."""
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    if request["model"] not in ("counts.json", "learned.json"):
        raise ValueError("Choose counts.json or learned.json.")
    model = json.loads(Path(request["model"]).read_text(encoding="utf-8"))
    # count.py stores whole counts and train.py stores probabilities.
    # Both save the column order alongside the rows that use it.
    response = generate(
        model["chars"],
        model["rows"],
        request["prompt"],
        request["seed"],
        request["max_new_tokens"],
    )
    Path("response.json").write_text(
        json.dumps(response, indent=2) + "\n", encoding="utf-8"
    )
    print(response["full_text"])


if __name__ == "__main__":
    main()
