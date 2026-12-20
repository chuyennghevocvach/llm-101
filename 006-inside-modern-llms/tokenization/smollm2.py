"""Inspect the base SmolLM2 tokenizer, input embeddings and final hidden states."""

import sys
import unicodedata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SENTENCE = "Hôm qua ba mua ba con ba ba."


def preview(vector: torch.Tensor) -> str:
    """Show the first three coordinates. All comparisons use the whole vector."""
    return " ".join(f"{value:.5f}" for value in vector[:3].tolist())


def main() -> None:
    """Use the pinned model or a local copy of that snapshot supplied on the command line."""
    source = sys.argv[1] if len(sys.argv) > 1 else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    for text in (
        "The red kite was stuck in a tree.",
        "ba",
        " ba",
        "ba ba",
        " ba ba",
        unicodedata.normalize("NFC", "bà"),
        unicodedata.normalize("NFD", "bà"),
        SENTENCE,
    ):
        ids = tokenizer.encode(text, add_special_tokens=False)
        # repr keeps the space in ' ba' visible. Both spellings of 'bà' look alike.
        print(repr(text), text.encode("utf-8").hex(" "))
        print(ids, tokenizer.convert_ids_to_tokens(ids))
        if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"Round trip failed for {text!r}")

    model = AutoModelForCausalLM.from_pretrained(
        source, revision=REVISION, use_safetensors=True, dtype=torch.float32
    )
    model.eval()
    inputs = tokenizer(SENTENCE, add_special_tokens=False, return_tensors="pt")
    # Find the positions of the actual token for ' ba' instead of assuming an ID.
    (target,) = tokenizer.encode(" ba", add_special_tokens=False)
    positions = [
        i for i, token in enumerate(inputs.input_ids[0].tolist()) if token == target
    ]
    if len(positions) != 4:
        raise ValueError(f"Expected four matches, found {positions}")

    with torch.inference_mode():
        output = model(**inputs, output_hidden_states=True, use_cache=False)
    # Select the only sentence in the batch. Position 5 is the sixth token.
    embeddings = output.hidden_states[0][0]
    final = output.hidden_states[-1][0]
    print("Embedding shape:", tuple(embeddings.shape))
    print("Position | ID | input (first 3) | final (first 3)")
    for i in positions:
        print(i, target, preview(embeddings[i]), preview(final[i]), sep=" | ")

    first, second = positions[:2]
    print(
        "Same input for all four:",
        all(torch.equal(embeddings[first], embeddings[i]) for i in positions[1:]),
    )
    print("Same final state for first two:", torch.equal(final[first], final[second]))


if __name__ == "__main__":
    main()
