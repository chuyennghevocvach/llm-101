"""One supervised pass over separate practice questions using the lesson 005 model."""

from copy import deepcopy
from typing import TypedDict

import torch
from torch import nn
from torch.nn import functional as F


class Example(TypedDict):
    """The prompt includes the separator space immediately before the answer."""

    prompt: str
    answer: str


def training_pair(
    example: Example, vocabulary: dict[str, int], context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift targets one character left and ignore predictions inside the prompt."""
    prompt, answer = example["prompt"], example["answer"]
    if not prompt.strip() or not answer.strip():
        raise ValueError("Both the prompt and the answer must contain text.")
    if len(prompt + answer) - 1 > context_length:
        raise ValueError("The example exceeds the context window.")

    # Reuse the original IDs. A missing character raises KeyError instead of
    # silently changing the vocabulary or discarding part of an answer.
    ids = torch.tensor([vocabulary[char] for char in prompt + answer])
    inputs = ids[:-1]
    targets = ids[1:].clone()
    # For "Q? " + "two", the last space predicts 't'. Keep that target.
    # Inputs: Q ? _ t w     Targets: ignore ignore t w o
    targets[: len(prompt) - 1] = -100
    return inputs, targets


def fine_tune_copy(
    baseline: nn.Module,
    vocabulary: dict[str, int],
    examples: list[Example],
    held_out_prompts: set[str],
    context_length: int,
) -> nn.Module:
    """Train only a copy. Expect model(input_ids) to return [batch, time, vocab] logits."""
    if not examples or not held_out_prompts:
        raise ValueError("Provide separate practice and held-out prompts.")
    reserved = {prompt.strip().casefold() for prompt in held_out_prompts}
    if any(row["prompt"].strip().casefold() in reserved for row in examples):
        raise ValueError("A practice question appears in the held-out set.")

    model = deepcopy(baseline).requires_grad_(True).train()
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    for row in examples:
        inputs, targets = training_pair(row, vocabulary, context_length)
        optimizer.zero_grad()
        # Add a batch dimension for the model, then select the single example.
        logits = model(inputs.unsqueeze(0).to(device))
        loss = F.cross_entropy(logits[0], targets.to(device), ignore_index=-100)
        loss.backward()
        optimizer.step()
    return model.eval()
