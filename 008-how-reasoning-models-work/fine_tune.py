"""Prepare Chapter 008 examples and optionally fine-tune a copy of TinyGPT.

Importing this module or building the practice sheet does not start training.
Only fine_tune_copy updates weights. It never writes a checkpoint.
"""

from copy import deepcopy
from typing import TypedDict

import torch
from torch import nn
from torch.nn import functional as F


class Example(TypedDict):
    """Keep the exact prompt and answer, including any final spaces."""

    prompt: str
    answer: str


def balanced_practice() -> list[Example]:
    """Build Section 7's proposed 32 one-word examples in memory.

    The four pairs in practice.json illustrate the loss mask separately.
    The held-out questions use three or four starting apples and other names.
    """
    words = "zero one two three four five six".split()
    examples: list[Example] = []
    for giver, receiver in (("Sam", "Bea"), ("Max", "Ivy")):
        for start in (5, 6):
            # Work backward from the count we want to teach. To leave two
            # apples, Sam must give away three of five or four of six.
            # Each answer gets 2 name pairs x 2 starts x 2 wordings = 8 rows.
            for left in (1, 2, 3, 4):
                initial = words[start]
                gift = words[start - left]
                # The space after "has" belongs to the prompt. The one after
                # "two" belongs to the answer. Chapter 005 accepts "two appl"
                # but would give "twoapple" zero for a missing word boundary.
                answer = words[left] + " "
                prompts = (
                    f"{giver} has {initial} apples. He gives {receiver} {gift}. "
                    f"{giver} has ",
                    f"{giver} had {initial} apples and gave {gift} to {receiver}. "
                    f"{giver} kept ",
                )
                for prompt in prompts:
                    examples.append({"prompt": prompt, "answer": answer})
    return examples


def training_pair(
    example: Example, vocabulary: list[str] | dict[str, int], context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one input and its next-character targets, both indexed from zero.

    Accept Chapter 005's ordered alphabet or its character-to-ID mapping.
    An unknown character raises KeyError. Reject empty and overlong examples.
    """
    prompt, answer = example["prompt"], example["answer"]
    # Only trim for this check. Stripping the text we encode would silently
    # delete the last target in "three " from the proposed practice sheet.
    if not prompt.strip() or not answer.strip():
        raise ValueError("Both the prompt and the answer must contain text.")
    if len(prompt + answer) - 1 > context_length:
        raise ValueError("The example exceeds the context window.")

    # vocabulary.json is an ordered list. Its index is the row TinyGPT
    # learned for that character. In the saved model space is 0 and t is 30.
    if isinstance(vocabulary, list):
        vocabulary = {char: index for index, char in enumerate(vocabulary)}
    ids = torch.tensor([vocabulary[char] for char in prompt + answer])

    # Sam's short prompt and "three then four" give 45 + 15 = 60 IDs.
    # Row 0 reads f (ID 17) with target i (ID 20). We need 59 pairs.
    # The slices overlap in memory. Without a clone, masking the targets
    # would also overwrite the question in inputs.
    inputs = ids[:-1]
    targets = ids[1:].clone()

    # An underscore denotes a space. The last prompt character already
    # predicts the first answer character, so keep row 44 in the loss.
    # Row             43     44     45    ...    55     56
    # Input            .      _      t            _      f
    # Target         skip     t      h            f      o
    # At row 56 the visible answer is "three then f". Grade the probability
    # of o from the sheet even if the model would choose i and write "five".
    # Use -100 for skipped targets. ID 0 already means a real space.
    targets[: len(prompt) - 1] = -100
    return inputs, targets


def fine_tune_copy(
    baseline: nn.Module,
    vocabulary: list[str] | dict[str, int],
    examples: list[Example],
    held_out_prompts: set[str],
    context_length: int,
) -> nn.Module:
    """Take one supervised AdamW step per row and return the copy in eval mode.

    The caller supplies the training order and the reserved test prompts.
    Check paraphrases separately. The overlap check only ignores case and
    surrounding whitespace. No held-out answers are needed for training.
    """
    if not examples or not held_out_prompts:
        raise ValueError("Provide separate practice and held-out prompts.")
    reserved = {prompt.strip().casefold() for prompt in held_out_prompts}
    if any(row["prompt"].strip().casefold() in reserved for row in examples):
        raise ValueError("A practice question appears in the held-out set.")

    # Assignment alone would give the same weights a second name. Deepcopy
    # gives the optimizer independent tensors and preserves step 950.
    model = deepcopy(baseline).requires_grad_(True).train()
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    for row in examples:
        inputs, targets = training_pair(row, vocabulary, context_length)
        # Start a fresh gradient for this example. AdamW retains its running
        # statistics across rows, just as Adam did across names in Chapter 003.
        optimizer.zero_grad()

        # For Sam's demonstration, [59] becomes a batch of one [1, 59].
        # TinyGPT returns [1, 59, 36]. Row 44 of logits[0] has 36 scores
        # for the first letter. Column 30 is the score for the target t.
        logits = model(inputs.unsqueeze(0).to(device))

        # Cross-entropy averages over the 15 answer positions. The first 44
        # targets are ignored, but attention can still read the whole prompt.
        # In Section 7, "two " contributes four targets, including the space.
        loss = F.cross_entropy(logits[0], targets.to(device), ignore_index=-100)
        # Find the gradient of that loss, then update only the copied model.
        # These steps use the supplied answer characters, never GRPO rewards.
        loss.backward()
        optimizer.step()
    return model.eval()
