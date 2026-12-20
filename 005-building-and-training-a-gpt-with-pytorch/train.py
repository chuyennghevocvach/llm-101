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
    """Take all consecutive 65-character windows inside individual stories."""
    rows = []
    for story in stories:
        if len(story) <= CONTEXT:
            raise ValueError("Each story needs at least 65 characters.")
        unknown = set(story) - ids.keys()
        if unknown:
            raise ValueError(f"Characters missing from training: {sorted(unknown)}")
        tokens = torch.tensor([ids[ch] for ch in story])
        rows.append(tokens.unfold(0, CONTEXT + 1, 1))
    return torch.cat(rows)


def loss_for(model: TinyGPT, rows: Tensor) -> Tensor:
    """Score each position against the next character in its own story."""
    # For "Tom r", the two rows would be "Tom " and "om r".
    inputs, targets = rows[:, :-1], rows[:, 1:]
    scores = model(inputs)
    # 16 training rows x 64 positions = 1,024 scores per character class.
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten())


def prepare_data() -> tuple[list[str], Tensor, Tensor]:
    """Build the vocabulary on the training side of a story-level split."""
    lines = Path("stories.txt").read_text(encoding="utf-8").splitlines()
    stories = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    cut = len(stories) * 4 // 5
    if not 0 < cut < len(stories):
        raise ValueError("Need at least two different stories.")
    # Reserve the final fifth before assigning IDs. Space has ID 0 here.
    alphabet = sorted(set("".join(stories[:cut])))
    ids = {ch: i for i, ch in enumerate(alphabet)}
    train = windows(stories[:cut], ids)
    validation = windows(stories[cut:], ids)
    return alphabet, train, validation


def main() -> None:
    """Keep the earliest checkpoint with the lowest validation loss."""
    torch.set_num_threads(1)
    torch.manual_seed(42)
    alphabet, train, validation = prepare_data()
    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / "vocabulary.json").write_text(
        json.dumps(alphabet) + "\n", encoding="utf-8"
    )
    model = TinyGPT(len(alphabet), block_size=CONTEXT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)

    best = float("inf")
    # Follow the first three characters of the first story ("Tom").
    target = int(train[0, 3])
    history = ["step,training_loss,validation_loss,first_target_probability"]
    for step in range(STEPS + 1):
        if step:
            model.train()
            batch = train[torch.randint(len(train), (BATCH,))]
            optimizer.zero_grad()
            loss_for(model, batch).backward()
            optimizer.step()

        if step % CHECK_EVERY == 0:
            # Use the same windows each time. Step zero is the untrained model.
            model.eval()
            with torch.no_grad():
                train_loss = loss_for(model, train).item()
                val_loss = loss_for(model, validation).item()
                probabilities = model(train[:1, :3])[0, -1].softmax(dim=-1)
                probability = probabilities[target].item()
            history.append(f"{step},{train_loss:.7f},{val_loss:.7f},{probability:.7f}")
            print(history[-1], flush=True)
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
