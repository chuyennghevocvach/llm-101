"""Inspect the base SmolLM2 tokenizer, input embeddings and final hidden states."""

import sys
import unicodedata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Pin the tokenizer and the weights together. ID 25594 means " ba" in
# this vocabulary. The toy tokenizer in paper.py uses its own small IDs.
MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SENTENCE = "Hôm qua ba mua ba con ba ba."


def preview(vector: torch.Tensor) -> str:
    """Format just three of the 576 numbers, rounded to five decimal places."""
    # The article shows only the first column. Keep two more here so
    # we can see how a row changes beyond its first number.
    return " ".join(f"{value:.5f}" for value in vector[:3].tolist())


def main() -> None:
    """Inspect the token boundaries, then follow all four copies of " ba".

    Pass a local snapshot directory as the only argument to work offline.
    The example numbers below come from the recorded run in smollm2.txt.
    """
    source = sys.argv[1] if len(sys.argv) > 1 else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    # For the kite story, we use only the first sentence. Its 33 characters
    # become nine tokens. The 68-to-64 exercise in paper.py uses a longer
    # story and a hand-picked rule that joins an e to the following space.
    for text in (
        "The red kite was stuck in a tree.",
        # Compare 8094 ("ba") with 25594 (" ba"). Here the space goes
        # with the following letters, so adding it can change just one ID.
        "ba",
        " ba",
        "ba ba",
        " ba ba",
        # Two ways of storing the same visible accent. NFC uses one à
        # (c3 a0 in UTF-8). NFD uses a followed by a grave mark (61 cc 80).
        unicodedata.normalize("NFC", "bà"),
        unicodedata.normalize("NFD", "bà"),
        SENTENCE,
    ):
        # Count only pieces of the supplied text. An extra start marker
        # would shift every position we look up later by one.
        ids = tokenizer.encode(text, add_special_tokens=False)
        # repr shows the leading space inside the quotes. Read the next
        # line as IDs and their spellings. The tokenizer writes Ġ for
        # the space that the article displays as a middle dot.
        print(repr(text), text.encode("utf-8").hex(" "))
        print(ids, tokenizer.convert_ids_to_tokens(ids))
        # Decode the whole sequence. A token can hold only part of a
        # character's bytes. The original spaces and accents must survive.
        if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"Round trip failed for {text!r}")

    model = AutoModelForCausalLM.from_pretrained(
        source, revision=REVISION, use_safetensors=True, dtype=torch.float32
    )
    # eval() switches off training behavior such as dropout. We will
    # read the rows for an existing sentence without generating new text.
    model.eval()
    inputs = tokenizer(SENTENCE, add_special_tokens=False, return_tensors="pt")
    # The trailing comma unpacks exactly one ID from [25594]. Look it up
    # from the tokenizer so the comparison uses the same vocabulary.
    # inputs.input_ids has shape [1, 13]. Select sentence 0 and count
    # from zero. The four matches are at positions 5, 8, 10 and 11.
    (target,) = tokenizer.encode(" ba", add_special_tokens=False)
    positions = [
        i for i, token in enumerate(inputs.input_ids[0].tolist()) if token == target
    ]
    if len(positions) != 4:
        raise ValueError(f"Expected four matches, found {positions}")

    # One pass evaluates all 13 positions. We want the intermediate rows
    # for inspection. We can skip gradient tracking and the key/value
    # cache because we won't train or append another token here.
    with torch.inference_mode():
        output = model(**inputs, output_hidden_states=True, use_cache=False)
    # The first index picks a stage, the second picks our only sentence.
    # Stage 0 gives the embedding lookup. Stage -1 gives the final rows.
    # Both selections leave [13, 576]. For example, embeddings[5][0]
    # is the first number at the sixth token, about 0.02161.
    embeddings = output.hidden_states[0][0]
    final = output.hidden_states[-1][0]
    print("Embedding shape:", tuple(embeddings.shape))
    print("Position | ID | input (first 3) | final (first 3)")
    for i in positions:
        print(i, target, preview(embeddings[i]), preview(final[i]), sep=" | ")

    # Compare all 576 numbers before rounding. Each occurrence looks up
    # the same embedding. The first two final rows start near -0.18659
    # and 0.23825. Both position and preceding text changed, so this
    # alone cannot tell us which meaning the model assigned to "ba".
    first, second = positions[:2]
    print(
        "Same input for all four:",
        all(torch.equal(embeddings[first], embeddings[i]) for i in positions[1:]),
    )
    print("Same final state for first two:", torch.equal(final[first], final[second]))


if __name__ == "__main__":
    main()
