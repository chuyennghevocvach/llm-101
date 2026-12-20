"""Complete a word using one saved table and the settings in request.json."""

import json
import random
from pathlib import Path


def generate(
    chars: str, rows: list[list[float]], prompt: str, seed: int, limit: int
) -> dict[str, str | list[int]]:
    """Draw from the last character's row until a period or the token limit."""
    if any(ch == "." or ch not in chars for ch in prompt):
        raise ValueError("Use letters from the vocabulary or an empty prompt.")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer.")

    # "ba" starts at row 1, just like "ca". An empty prompt starts at row 0.
    current = chars.index(prompt[-1]) if prompt else 0
    rng = random.Random(seed)
    new_ids = []
    reason = "max_new_tokens"
    for _ in range(limit):
        # Counts 1 and 2 give the same odds as weights 1/3 and 2/3.
        current = rng.choices(range(len(chars)), weights=rows[current], k=1)[0]
        new_ids.append(current)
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
    """Run the saved request and write the response alongside it."""
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    if request["model"] not in ("counts.json", "learned.json"):
        raise ValueError("Choose counts.json or learned.json.")
    model = json.loads(Path(request["model"]).read_text(encoding="utf-8"))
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
