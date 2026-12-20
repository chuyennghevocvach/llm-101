"""Step 3. Complete the prompt in request.json using the saved counts."""

import json
from pathlib import Path

from tokenizer import decode, encode

# Each context has a table of votes. For "I was" it is {2: 4} because
# all four passages continue with token 2 (" thirsty").
Model = dict[tuple[int, ...], dict[int, int]]


def load_model(path: Path) -> Model:
    """Group the rows in model.json by the sequence of IDs they follow."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    model: Model = {}
    for row in rows:
        # {"context": [0, 1], "next_id": 2, "count": 4}
        # becomes model[(0, 1)][2] = 4. A tuple can be a dictionary key.
        context = tuple(row["context"])
        if context not in model:
            model[context] = {}
        next_id = row["next_id"]
        model[context][next_id] = row["count"]
    return model


def generate(prompt_ids: list[int], model: Model, limit: int) -> tuple[list[int], str]:
    """Return the generated token IDs and the reason generation stopped.

    Stop at the token limit (max_new_tokens) or when the model has no
    votes for the current sequence (no_match).
    """
    # For "I was", context starts as [0, 1]. After predicting " thirsty",
    # context is [0, 1, 2] and new_ids is [2]. The prompt stays [0, 1].
    context = prompt_ids.copy()
    new_ids: list[int] = []
    finish_reason = "max_new_tokens"

    for _ in range(limit):
        # "I was" matches the start of every line. "I went" uses familiar
        # tokens too, but no line starts that way, so it has no votes.
        votes = model.get(tuple(context))
        if not votes:
            finish_reason = "no_match"
            break

        # For the kitchen prompt, votes is {11: 3, 14: 1}. max compares
        # 3 votes for " glass" with 1 for " bottle" and returns ID 11.
        # A tie goes to the first candidate seen for this context in training.
        next_id = max(votes, key=votes.get)
        new_ids.append(next_id)
        # After we add " glass", the next lookup gives {12: 3} for " of".
        context.append(next_id)

    return new_ids, finish_reason


def main() -> None:
    """Read the request, generate a continuation and save the response."""
    # json.loads turns the request into a dictionary. In the supplied
    # example, request["prompt"] ends in "get a" and max_new_tokens is 4.
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))

    # This example only supports greedy decoding with model.json.
    # After "a glass of", greedy picks " water" (2 votes) over " milk" (1).
    if request["model"] != "model.json" or request["decoding"] != "greedy":
        raise ValueError("This example supports only model.json and greedy decoding.")

    # A limit of 2 adds " glass of" to the prompt. A limit of 0 adds nothing.
    # Reject JSON true and false, which Python would otherwise count as 1 and 0.
    limit = request["max_new_tokens"]
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer.")

    # The vocabulary tells us what ID 11 means (" glass"). The model
    # tells us how often it followed the prompt (3 times). We no longer
    # need training.txt.
    vocabulary = json.loads(Path("tokenizer.json").read_text(encoding="utf-8"))
    model = load_model(Path(request["model"]))

    # "I was" becomes [0, 1]. "I was sleepy" fails here because the
    # vocabulary has no ID for " sleepy".
    try:
        prompt_ids = encode(request["prompt"], vocabulary)
    except ValueError as error:
        raise SystemExit(f"Unknown token in prompt: {error}") from error

    # Ask for 5 tokens and we still get only 4. No passage continues
    # after "a glass of water.", so the fifth lookup ends with no_match.
    new_ids, finish_reason = generate(prompt_ids, model, limit)
    if finish_reason == "no_match":
        print("No training passage continued from this exact sequence.")

    # [11, 12, 13, 3] becomes " glass of water.", including the first space.
    completion = decode(new_ids, vocabulary)

    # If the prompt already ends in "a bottle", the model adds only
    # " of water." The word "bottle" appears in full_text, outside completion.
    response = {
        "new_ids": new_ids,
        "completion": completion,
        "full_text": request["prompt"] + completion,
    }

    # Save the IDs and text together in response.json. For the original
    # request, the terminal prints the sentence ending in "a glass of water."
    data = json.dumps(response, indent=2)
    Path("response.json").write_text(data + "\n", encoding="utf-8")
    print(response["full_text"])


if __name__ == "__main__":
    main()
