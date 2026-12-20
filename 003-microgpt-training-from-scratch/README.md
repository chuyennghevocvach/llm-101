# 003 — MicroGPT — Training from Scratch

Where did the first number in the period’s embedding come from? Start with the [four red kite stories](stories.txt) and reproduce the [lesson 002 checkpoint](../002-microgpt-inference-from-scratch/model/) using Python 3.12 on a CPU. No packages, downloads or pretrained weights are required.

This folder has its own [microgpt.py](microgpt.py). It keeps track of how each weight affects the loss. [train.py](train.py) uses those gradients to update the weights with Adam.

## Train

From the root of `llm-101`, run

```sh
cd 003-microgpt-training-from-scratch
python3.12 -B train.py
```

[train.py](train.py) initializes fresh weights every run. It writes exactly three files under this chapter’s `model/` directory. Each run replaces those files, so keep a copy elsewhere to preserve a previous run.

- `config.json` describes the architecture and dimensions.
- `tokenizer.json` maps the characters to IDs and records the end marker.
- `weights.json` holds the nine matrices after training.

The program reopens all three files with its own `load_model` function to find the first value in the period’s row. Resuming Adam would also require its step counter and moving averages.

## Follow the first update

Read [the recorded run](training.txt) alongside the program.

1. `initialize` draws 1,216 parameters from a normal distribution with mean 0 and standard deviation 0.1 using seed 42. The [lesson 002 matrix table](../002-microgpt-inference-from-scratch/README.md#follow-one-prediction) gives the dimensions.
2. `forward` returns one row per character. In the first story, row 32 predicts a space and row 33 predicts T. `story_loss` averages 42 negative log probabilities, including the end marker after the final period.
3. `Value.backward` adds contributions from every use of each parameter. `dot` records the local slopes of a whole dot product directly to save intermediate objects. The first period weight has gradient 0.000843723.
4. `Adam.update` uses a learning rate of 0.02, decay factors of 0.9 and 0.99 and a denominator offset of 1e-8. After the first update the weight is −0.041695631. Gradients start afresh for the next story. The moving averages persist.
5. `report` measures each story at the same weights and averages the four losses equally. The first story alone starts at 2.959560. The four-story mean starts at 2.947077 and ends at 0.058266 after 30 passes in file order.

The model is inspired by [Andrej Karpathy’s MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/). Our model uses one block, one attention head, width 8 and a 16-unit feed-forward layer. The first character is given. The end marker is a target only.

## Check the two periods

The first update makes a space after `tree.` more likely, while T after the space falls from 4.46% to 4.25%. That T is one of 42 targets. The mean loss on the story falls from 2.959560 to 2.740908.

To reproduce the extra figures in the article, start `python3.12 -B` in this chapter’s folder and paste the following. It uses the initial random weights and writes no files. We rebuild the weights for the second calculation so that the first calculation’s gradients cannot carry over.

```python
import random
from train import HERE, initialize, story_loss
from microgpt import forward

stories = (HERE / "stories.txt").read_text(encoding="utf-8").splitlines()
alphabet = "".join(sorted(set("".join(stories))))
story = stories[0]
ids = [alphabet.index(c) for c in story]
end = len(alphabet)

weights = initialize(end + 1, random.Random(42))
probability = forward(ids, weights)[-1][end]
probability.backward()
print(f"End probability slope: {weights['position'][41][0].grad:+.9f}")

weights = initialize(end + 1, random.Random(42))
loss = story_loss(story, alphabet, weights)
loss.backward()
print(f"First story loss: {loss.data:.12f}")
print(f"First period: {weights['position'][32][0].grad:+.9f}")
print(f"Last period:  {weights['position'][41][0].grad:+.9f}")
print(f"Shared row:   {weights['token'][1][0].grad:+.9f}")
```

```text
End probability slope: -0.005073675
First story loss: 2.959560373419
First period: -0.001273923
Last period:  +0.002117646
Shared row:   +0.000843723
```

The first result describes the probability of stopping. The last three slopes describe the mean loss. Each position contributes once to the sum of its position row and character row. Both periods share character ID 1. The contributions from positions 32 and 41 therefore add up to the slope for the shared weight. To check the final position alone, multiply the end probability slope by `-1 / probability.data` and divide by `len(story)`.


## Use your checkpoint with lesson 002

From the chapter 003 folder, pass the new checkpoint directory to [chapter 002’s inference script](../002-microgpt-inference-from-scratch/inference.py). The reference files stay untouched.

```sh
python3.12 -B ../002-microgpt-inference-from-scratch/inference.py model
```

With the original stories, look for `37.333032%` and `The red kite was stuck in a tree. Mia stood.`. A space precedes both names.

## Check the implementation

Run from the chapter 003 folder.

```sh
python3.12 -B -m unittest -v
```

[The tests](test_training.py) check shared gradients, next-character targets, the context limit and a finite difference in each matrix. A separate check saves and reloads a model with a different alphabet. The training test copies only `microgpt.py`, `train.py` and `stories.txt` into a temporary directory and compares the new trace with `training.txt`. When chapter 002 is present, a separate test compares all 1,216 weights with its checkpoint, allowing for floating-point rounding, and runs its inference script on the three new files. The 40 entries that stay at initialization are the eight input weights for ID 19 and four unused position rows.

For a separate experiment, copy this chapter’s `train.py`, `stories.txt` and [microgpt.py](microgpt.py) into an empty folder. Run `python3.12 -B train.py` there. Keep one story of 1–48 characters per line. The trainer sorts the distinct characters to assign IDs, so changing the alphabet can change every row lookup. The recorded results and tests refer to the original stories and their order. These measurements describe the training data only.

---

[All chapters](../README.md) · [Next · 004 — Understanding Self-Attention](../004-understanding-self-attention/README.md)
