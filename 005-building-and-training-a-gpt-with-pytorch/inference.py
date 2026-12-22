"""Generate continuations and score the fixed questions without updating TinyGPT."""

import argparse
import json
import re
from pathlib import Path

import torch

from tiny_gpt import TinyGPT


@torch.no_grad()
def generate(model: TinyGPT, alphabet: list[str], prompt: str, limit: int) -> str:
    """Pick the top character at each step. Return only the new text.

    The prompt must fit in the context and use the checkpoint's alphabet.
    There is no stop marker in this vocabulary. Keep even the final space.
    """
    if not prompt or len(prompt) > model.block_size or limit < 1:
        raise ValueError(
            "Use a nonempty prompt within the context and a positive limit."
        )
    ids = {ch: i for i, ch in enumerate(alphabet)}
    unknown = set(prompt) - ids.keys()
    if unknown:
        raise ValueError(f"Unknown characters: {sorted(unknown)}")
    # "Tom" -> [10, 26, 24]. In Chapter 002, 26 ended a name. Here it
    # stands for o. A missing or extra space changes what the model sees.
    tokens = [ids[ch] for ch in prompt]
    for _ in range(limit):
        # Keep all generated IDs for the result, but show TinyGPT only
        # the last 64. With 65 IDs so far, the slice drops the first one.
        # Wrapping the slice in a list makes a batch of one passage.
        inputs = torch.tensor([tokens[-model.block_size :]])
        # [0, -1] selects passage 0 and its last position. For "Tom" this
        # gives 36 logits after m. Softmax preserves their order, so argmax
        # can pick the winner directly. A tie goes to the lowest ID.
        scores = model(inputs)[0, -1]
        tokens.append(int(scores.argmax()))

    # One token per character lets us skip the prompt using its text length.
    # The first saved reply, "can the ", ends with a space at index 7.
    return "".join(alphabet[i] for i in tokens[len(prompt) :])


def score(answer: str, expected: str) -> int:
    """Give one point for the expected number word followed by a separator."""
    # match starts at the first character. Group 1 captures the letters,
    # while [ .,] requires a space, period or comma immediately afterward.
    # "two appl" and "Two, yes" count for two. Both "two" and "twoapple"
    # lack the separator after o. Always writing "two appl" scores 4/8
    # on the fixed prompts. Always writing "two" scores 0/8.
    first = re.match(r"([a-z]+)[ .,]", answer.lower())
    return int(first is not None and first[1] == expected)


def evaluate(folder: Path) -> dict:
    """Read the selected snapshot, never using the answer key to generate text."""
    saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    alphabet = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
    # Two lists of 36 characters can have the same length but different
    # orders. Row 24 must still describe m when we reload the weights.
    if alphabet != saved["alphabet"]:
        raise ValueError("The vocabulary must match the saved IDs.")
    model = TinyGPT(len(alphabet), block_size=saved["context"])
    # Construction allocates the tables. Loading fills them with the saved
    # numbers (step 950 for baseline/). eval() alone would leave random weights.
    model.load_state_dict(saved["weights"])
    model.eval()
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    if request["decoding"] != "greedy":
        raise ValueError("This exercise uses greedy decoding.")

    # Keep the opening separate so we can tell which of the 96 new
    # characters the model wrote. Only the questions below get points.
    stories = []
    for prompt in request["stories"]:
        text = generate(model, alphabet, prompt, request["story_characters"])
        stories.append({"prompt": prompt, "continuation": text})

    answers = []
    for question in request["questions"]:
        prompt, expected = question["prompt"], question["expected"]
        limit = request["answer_characters"]
        # For the first question, 49 prompt characters + 8 new ones = 57.
        # Keep the initial apple count in view for the whole answer.
        if len(prompt) + limit > model.block_size:
            raise ValueError("Keep the full question in view for every answer.")
        # Only the prompt goes to the model. Retain the raw reply as well
        # as the score so Chapter 008 can compare each pair of answers.
        answer = generate(model, alphabet, prompt, limit)
        answers.append({**question, "answer": answer, "score": score(answer, expected)})
    return {
        "step": saved["step"],
        "stories": stories,
        "answers": answers,
        "total": sum(row["score"] for row in answers),
        "possible": len(answers),
    }


def main() -> None:
    """Read the baseline by default, or supply a separate training output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=Path("baseline"), nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.folder), indent=2))


if __name__ == "__main__":
    main()
