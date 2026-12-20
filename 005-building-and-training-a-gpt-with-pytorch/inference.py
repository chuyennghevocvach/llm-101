"""Generate continuations and score the fixed questions without updating TinyGPT."""

import argparse
import json
import re
from pathlib import Path

import torch

from tiny_gpt import TinyGPT


@torch.no_grad()
def generate(model: TinyGPT, alphabet: list[str], prompt: str, limit: int) -> str:
    """Return only the new characters. Never shorten an unknown prompt silently."""
    if not prompt or len(prompt) > model.block_size or limit < 1:
        raise ValueError(
            "Use a nonempty prompt within the context and a positive limit."
        )
    ids = {ch: i for i, ch in enumerate(alphabet)}
    unknown = set(prompt) - ids.keys()
    if unknown:
        raise ValueError(f"Unknown characters: {sorted(unknown)}")
    tokens = [ids[ch] for ch in prompt]
    for _ in range(limit):
        # With 65 characters written, positions 1 through 64 are still visible.
        inputs = torch.tensor([tokens[-model.block_size :]])
        scores = model(inputs)[0, -1]
        tokens.append(int(scores.argmax()))
    return "".join(alphabet[i] for i in tokens[len(prompt) :])


def score(answer: str, expected: str) -> int:
    """For example, 'Two appl' earns a point for two. 'twenty' does not."""
    first = re.match(r"([a-z]+)[ .,]", answer.lower())
    return int(first is not None and first[1] == expected)


def evaluate(folder: Path) -> dict:
    """Read the selected snapshot, never using the answer key to generate text."""
    saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    alphabet = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
    if alphabet != saved["alphabet"]:
        raise ValueError("The vocabulary must match the saved IDs.")
    model = TinyGPT(len(alphabet), block_size=saved["context"])
    model.load_state_dict(saved["weights"])
    model.eval()
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    if request["decoding"] != "greedy":
        raise ValueError("This exercise uses greedy decoding.")
    stories = []
    for prompt in request["stories"]:
        text = generate(model, alphabet, prompt, request["story_characters"])
        stories.append({"prompt": prompt, "continuation": text})

    answers = []
    for question in request["questions"]:
        prompt, expected = question["prompt"], question["expected"]
        limit = request["answer_characters"]
        if len(prompt) + limit > model.block_size:
            raise ValueError("Keep the full question in view for every answer.")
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
