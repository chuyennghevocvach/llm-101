"""Train a character model on stories only. Write fresh results to run/."""

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from tiny_gpt import TinyGPT

CONTEXT = 64
BATCH = 16
STEPS = 1000
CHECK_EVERY = 50
OUTPUT = Path("run")


def windows(stories: list[str], ids: dict[str, int]) -> Tensor:
    """Return one row of CONTEXT + 1 IDs for every valid starting position.

    Each story needs at least 65 characters from the training alphabet.
    The last character supplies the answer for the last input position.
    """
    rows = []
    for story in stories:
        if len(story) <= CONTEXT:
            raise ValueError("Each story needs at least 65 characters.")
        unknown = set(story) - ids.keys()
        if unknown:
            raise ValueError(f"Characters missing from training: {sorted(unknown)}")
        tokens = torch.tensor([ids[ch] for ch in story])
        # Slide a 65-character window along dimension 0 one place at a time.
        # A 66-character story gives two rows, tokens[0:65] and tokens[1:66].
        # Make windows before joining stories so the last sentence of one
        # story never has to predict the first letter of the next.
        rows.append(tokens.unfold(0, CONTEXT + 1, 1))
    return torch.cat(rows)


def loss_for(model: TinyGPT, rows: Tensor) -> Tensor:
    """Return the mean next-character penalty in nats across all positions."""
    # As with emma in Chapter 003, the text supplies its own answer key.
    # Use just "Tom r" to see how the slices line up. Here _ means space.
    #                      T   o   m   _   r
    # Full row            10  26  24   0  28
    # Input  rows[:, :-1] 10  26  24   0
    # Target rows[:, 1:]  26  24   0  28
    # At position 2 the target is ID 0. The mask keeps m from seeing the
    # space at position 3, where we use that space to predict r.
    inputs, targets = rows[:, :-1], rows[:, 1:]
    scores = model(inputs)

    # Flatten batch and position in the same order for both tensors.
    # [16, 64, 36] becomes [1024, 36] with 1024 matching target IDs.
    # Cross-entropy takes raw scores. It computes the negative log probability
    # of each target (about -ln(0.049121) = 3.013 for our initial space)
    # and averages the penalties. Don't apply softmax to the scores first.
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten())


def prepare_data() -> tuple[list[str], Tensor, Tensor]:
    """Return the ordered alphabet, training windows and validation windows."""
    lines = Path("stories.txt").read_text(encoding="utf-8").splitlines()
    # Keep the first copy of each story in file order. Split whole stories
    # before taking windows. Two neighboring windows share 64 of 65 characters,
    # so putting one on either side of the split would give away the answers.
    stories = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    cut = len(stories) * 4 // 5
    if not 0 < cut < len(stories):
        raise ValueError("Need at least two different stories.")
    # Only the first 16 stories define the 36 IDs. Reject any new validation
    # character so the alphabet stays fixed throughout training.
    alphabet = sorted(set("".join(stories[:cut])))
    ids = {ch: i for i, ch in enumerate(alphabet)}
    # Each story contributes its length minus 64 windows. In stories.txt:
    # training   2166 - 16 * 64 = 1142 rows
    # validation  455 -  4 * 64 =  199 rows from just four stories
    train = windows(stories[:cut], ids)
    validation = windows(stories[cut:], ids)
    return alphabet, train, validation


def main() -> None:
    """Keep the earliest checkpoint with the lowest validation loss."""
    torch.set_num_threads(1)
    # Set the seed once, before creating TinyGPT. This gives Section 2.1
    # and the trainer the same starting weights. Later draws choose batches.
    torch.manual_seed(42)
    alphabet, train, validation = prepare_data()
    # Refuse to overwrite an earlier run. Keep the supplied baseline/
    # intact so Chapter 008 can compare a separately trained copy with it.
    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / "vocabulary.json").write_text(
        json.dumps(alphabet) + "\n", encoding="utf-8"
    )
    model = TinyGPT(len(alphabet), block_size=CONTEXT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)

    best = float("inf")
    # Watch one prediction throughout training. In "Tom r", positions
    # 0 through 2 give [[10, 26, 24]]. The fourth character is space (ID 0).
    # Read both from the file so the example also works with other stories.
    prefix = train[:1, :3]
    target = int(train[0, 3])
    history = ["step,training_loss,validation_loss,first_target_probability"]
    for step in range(STEPS + 1):
        if step:
            model.train()
            # Pick 16 windows with replacement. A window can appear twice.
            batch = train[torch.randint(len(train), (BATCH,))]

            # Clear the previous slopes. Backpropagation adds contributions
            # from every use of a weight, including every m in this batch.
            # AdamW keeps its running averages across batches and applies
            # weight decay separately when it updates the weights.
            optimizer.zero_grad()
            loss_for(model, batch).backward()
            optimizer.step()

        if step % CHECK_EVERY == 0:
            # Score all windows with fixed weights, including at step zero.
            # The 21 readings in baseline/loss.csv use the same passages each
            # time. Validation contributes no gradients to the next update.
            model.eval()
            with torch.no_grad():
                train_loss = loss_for(model, train).item()
                val_loss = loss_for(model, validation).item()

                # [1, 3, 36] -> 36 scores after m -> one probability for space.
                # At step zero this gives 0.049121, printed as 4.9121% in 2.1.
                scores = model(prefix)
                p = scores[0, -1].softmax(dim=-1)
                probability = p[target].item()
            history.append(f"{step},{train_loss:.7f},{val_loss:.7f},{probability:.7f}")
            print(history[-1], flush=True)

            # In the supplied run the space peaked at step 400 and training
            # loss reached its minimum at 1000. Only validation loss chooses
            # the checkpoint (2.0872486 at step 950). A tie keeps the earlier
            # weights. Save enough to predict, omitting optimizer history.
            if val_loss < best:
                best = val_loss
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "step": step,
                        "alphabet": alphabet,
                        "context": CONTEXT,
                    },
                    OUTPUT / "model.pt",
                )
    (OUTPUT / "loss.csv").write_text("\n".join(history) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
