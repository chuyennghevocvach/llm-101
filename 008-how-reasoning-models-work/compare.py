"""Compare the frozen Chapter 005 TinyGPT with a copy trained on 32 examples."""

import json
import sys
from pathlib import Path

import torch

from apples import WORDS
from fine_tune import balanced_practice, fine_tune_copy

# The chapter folders sit side by side. Use the same model, generator and
# first-word grader even when we run this file from the repository root.
CHAPTER_005 = (
    Path(__file__).resolve().parents[1] / "005-building-and-training-a-gpt-with-pytorch"
)
sys.path.insert(0, str(CHAPTER_005))
from inference import generate, score  # noqa: E402
from tiny_gpt import TinyGPT  # noqa: E402

SEED = 42


def main() -> None:
    """Run one fixed CPU comparison in memory. Never save over the checkpoint."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    folder = CHAPTER_005 / "baseline"
    saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    alphabet = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
    if saved["step"] != 950 or saved["context"] != 64:
        raise ValueError("Use the step 950 checkpoint with a 64-character context.")
    # Row 0 means a space. Sorting or rebuilding the list could change which
    # character a row represents even if we still counted 36 characters.
    if len(alphabet) != 36 or alphabet != saved["alphabet"]:
        raise ValueError("Use the checkpoint's 36 characters in their original order.")

    original = TinyGPT(len(alphabet), block_size=saved["context"])
    original.load_state_dict(saved["weights"])
    original.requires_grad_(False).eval()

    request = json.loads((CHAPTER_005 / "request.json").read_text(encoding="utf-8"))
    recorded = json.loads((folder / "response.json").read_text(encoding="utf-8"))
    questions = request["questions"]
    reserved = {q["prompt"] for q in questions}
    limit = request["answer_characters"]
    if request["decoding"] != "greedy" or limit != 8:
        raise ValueError("Chapter 005 uses greedy decoding for eight new characters.")
    if len(questions) != 8 or len(reserved) != 8 or recorded["step"] != saved["step"]:
        raise ValueError("Use all eight distinct questions and their step 950 results.")

    # Check the last space in each prompt too. The answers in response.json
    # let us catch a changed prompt, answer key or baseline before training.
    frozen_replies: list[str] = []
    for question, row in zip(questions, recorded["answers"], strict=True):
        prompt, expected = question["prompt"], question["expected"]
        if prompt != row["prompt"] or expected != row["expected"]:
            raise ValueError("The test questions differ from Chapter 005.")
        if len(prompt) + limit > original.block_size:
            raise ValueError("The entire question and response must fit.")
        reply = generate(original, alphabet, prompt, limit)
        if reply != row["answer"] or score(reply, expected) != row["score"]:
            raise ValueError(f"Could not reproduce the frozen reply for {prompt!r}.")
        frozen_replies.append(reply)

    # Use the fixed order in balanced_practice(), once through the sheet.
    # Only the reserved prompt strings go to the overlap check. The four
    # demonstrations in practice.json and the test answers stay out.
    practice = balanced_practice()
    copy = fine_tune_copy(original, alphabet, practice, reserved, original.block_size)

    # load_state_dict copied the saved tensors into the model. Compare every
    # entry against the independently loaded values, even if the texts agree.
    for name, value in original.state_dict().items():
        if not torch.equal(value, saved["weights"][name]):
            raise RuntimeError(f"The original changed during training: {name}")

    print(f"CPU, seed {SEED}, {len(practice)} AdamW steps on the copy")
    print("Step 950 reproduced. Original weights unchanged.")
    original_total = copy_total = 0
    original_numbers = copy_numbers = 0
    for question, before in zip(questions, frozen_replies, strict=True):
        prompt, expected = question["prompt"], question["expected"]
        after = generate(copy, alphabet, prompt, limit)
        first, second = score(before, expected), score(after, expected)
        original_total += first
        copy_total += second

        # For a target of two, "three ap" has a number but earns zero.
        # Reuse the same word boundary for both checks. !r keeps the space
        # in 'can the ' visible just before the closing quote.
        had_number = int(any(score(before, word) for word in WORDS))
        has_number = int(any(score(after, word) for word in WORDS))
        original_numbers += had_number
        copy_numbers += has_number
        print(f"\n{prompt!r}  expected={expected!r}")
        print(f"  original {before!r}  number={had_number}  correct={first}")
        print(f"  copy     {after!r}  number={has_number}  correct={second}")

    print(f"\nNumber first: original {original_numbers}/8, copy {copy_numbers}/8")
    print(f"Correct:      original {original_total}/8, copy {copy_total}/8")


if __name__ == "__main__":
    main()
