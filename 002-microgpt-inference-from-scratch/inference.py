"""Run the red kite example with the supplied model or a chapter 003 checkpoint."""

import argparse
from pathlib import Path

from microgpt import Weights, forward, load_model

# Look for model/ beside this script, even when you run it from another folder.
# The examples below use this checkpoint and the exact prompt, ending at the period.
MODEL_DIR = Path(__file__).resolve().with_name("model")
PROMPT = "The red kite was stuck in a tree."


def encode(text: str, alphabet: str) -> list[int]:
    """Turn characters into IDs. For example, " T" becomes [0, 3]."""
    # The tokenizer puts the characters in ID order. The alphabet starts with
    # " .MT", so the period is 1 and the space before a name is 0.
    return [alphabet.index(char) for char in text]


def predict(ids: list[int], weights: Weights) -> list[float]:
    """The last row predicts what comes after the whole input."""
    # With PROMPT + " ", forward returns 34 rows of 20 probabilities each.
    # Counting from zero, row 32 predicts what follows the period and row 33
    # predicts what follows the space. Python selects the last row with [-1].
    return forward(ids, weights)[-1]


def generate(prompt: str, alphabet: str, w: Weights, limit: int = 16) -> str:
    """Append the most likely character until we reach the end or a limit."""
    ids = encode(prompt, alphabet)

    # The model has 48 position rows and 19 printable characters (IDs 0-18).
    # The extra output, ID 19, tells us to stop.
    context = len(w["position"])
    end = len(alphabet)
    if not 1 <= len(ids) <= context or limit < 0:
        raise ValueError("Check the prompt length and prediction limit.")

    # The default budget is 16 predictions. The first one gives us a space.
    for _ in range(limit):
        # With 48 inputs we can still predict a 49th character. We cannot
        # feed all 49 back into the model for another prediction.
        if len(ids) > context:
            break

        row = predict(ids, w)
        # Greedy decoding takes the largest probability on each step.
        # After "tree. ", max(row) is about 0.4603 and its index is 2 (M).
        winner = row.index(max(row))
        if winner == end:
            # After "Mia stood." the text has 44 characters. Leave <end> out.
            print(len(ids), "<end>")
            break

        # repr makes the first choice visible as 33 ' ' in the trace.
        print(len(ids), repr(alphabet[winner]))
        # Appending M changes the next input to "...tree. M". Now i gets 98.13%.
        ids.append(winner)
    return "".join(alphabet[i] for i in ids)


def score(prompt: str, suffix: str, alphabet: str, w: Weights) -> float:
    """Multiply the probabilities of the requested characters, including spaces."""
    if not prompt or not suffix:
        raise ValueError("Use a nonempty prompt and suffix.")
    ids = encode(prompt, alphabet)
    probability = 1.0
    # For " Tom" we ask four questions, each with a longer input.
    # The first is "How likely is a space after the period?"
    for char in suffix:
        target = alphabet.index(char)
        chance = predict(ids, w)[target]
        print(len(ids), repr(char), f"{chance:.6%}")

        # After two steps, the probability of " T" is approximately
        # 0.988340 (space) * 0.452645 (T given the space) = 0.4474, or 44.74%.
        # Only the printed values are rounded.
        probability *= chance

        # M scored higher (46.03%), but we are measuring " Tom". We append
        # T (45.26%) so the next step asks about o after "...tree. T".
        ids.append(target)

    # Including the chances of o and m gives 37.333032% for all four characters.
    return probability


def main(folder: Path = MODEL_DIR) -> None:
    # config.json gives the dimensions, tokenizer.json assigns the IDs,
    # and weights.json holds the nine matrices learned during training.
    alphabet, weights = load_model(folder)
    print("Characters in prompt:", len(PROMPT))

    print("Proposed continuation")
    chance = score(PROMPT, " Tom", alphabet, weights)
    print(f"Probability of ' Tom': {chance:.6%}")

    # Compare both initials using the same 34 characters of context.
    # The first column now shows character IDs (2 for M and 3 for T).
    print("After the space")
    row = predict(encode(PROMPT + " ", alphabet), weights)
    for char in "MT":
        i = alphabet.index(char)
        print(i, repr(char), f"{row[i]:.6%}")

    # Start again at the period. This time the model chooses every character.
    print("Greedy choices")
    story = generate(PROMPT, alphabet, weights)
    print("Greedy:", story)


if __name__ == "__main__":
    # From this folder, omit the argument to use the supplied model, or run
    # python3.12 inference.py ../003-microgpt-training-from-scratch/model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=MODEL_DIR)
    main(parser.parse_args().model)
