# 002 — MicroGPT — Inference from Scratch

From the repository root, run the example with Python 3.12. This folder contains everything you need besides the Python standard library.

```sh
cd 002-microgpt-inference-from-scratch
python3.12 -B inference.py
```

The last line reads `Greedy: The red kite was stuck in a tree. Mia stood.` So why did the program also print `34 'T' 45.264547%`?

## Two ways to continue the sentence

Open [inference.py](inference.py). Both loops start at the period. Both use `predict` to get the next character’s probabilities. Watch what happens after the space.

| Input ends in | `generate` picks the winner | `score` follows `" Tom"` |
| --- | --- | --- |
| `tree.` | space | space |
| `tree. ` | M | T |
| After the initial | i after M | o after T |

**Generation.** M wins with 46.03% against T’s 45.26%. Greedy decoding picks M every time. The loop stops when the end marker wins, when it has made 16 predictions or when the text exceeds 48 characters. In this story the end marker wins at length 44.

**Scoring.** The 34 in `34 'T'` counts the input characters. T has a 45.26% chance given the space. Starting at the period, the chance of both characters is 0.988340 × 0.452645, about 44.74%. Multiply again for o and m to get **37.333032%** for `" Tom"`. No random draws are needed.

## Follow one prediction

Start with `forward` in this folder’s [microgpt.py](microgpt.py). It uses ordinary floating-point numbers throughout. It returns one row per input position and one column per possible next ID. The last row predicts what comes next. In the **After the space** part of [example.txt](example.txt), the numbers 2 and 3 are the column IDs for M and T.

Try this from the chapter 002 folder.

```python
from inference import MODEL_DIR, PROMPT, encode, predict
from microgpt import load_model

alphabet, weights = load_model(MODEL_DIR)
ids = encode(PROMPT + " ", alphabet)
print(len(ids), ids[-2:])

row = predict(ids, weights)
print(f"M: {row[2]:.2%}")
print(f"T: {row[3]:.2%}")

ids.append(2)  # Append M, then ask about i.
row = predict(ids, weights)
print(f"i: {row[alphabet.index('i')]:.2%}")
```

```text
34 [1, 0]
M: 46.03%
T: 45.26%
i: 98.13%
```

The last two IDs are the period and space. To check the article’s arithmetic, pause in `forward` at `position == 33` and follow the first number in that space’s row.

| Variable | What to look for |
| --- | --- |
| `start` | Add the space and position embeddings to get 0.19715. |
| `update` | Attention uses the normalized input (0.55923). The period gets 2.493% of the attention. |
| `hidden` | Add the update to the original input. 0.19715 + 0.01472 gives 0.21187. |
| `wide` | Expand to 16 numbers. ReLU keeps seven positive entries. |
| `final` | Shrink back to eight and add again. 0.21187 + 0.01429 gives 0.22616. |
| `scores` | After normalization the first number is 0.61971. All eight contribute to M’s 5.47371 and T’s 5.45688. Softmax converts the 20 scores to probabilities. |

### What’s in the checkpoint?

[config.json](model/config.json) specifies the dimensions, [tokenizer.json](model/tokenizer.json) assigns character IDs and reserves ID 19 for the end marker, and [weights.json](model/weights.json) stores nine matrices.

| Matrix | Rows × columns |
| --- | --- |
| `token`, `output` | 20 × 8 each |
| `position` | 48 × 8 |
| `query`, `key`, `value`, `project` | 8 × 8 each |
| `expand`, `shrink` | 16 × 8 and 8 × 16 |

This model is based on [Andrej Karpathy’s MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/). Both names appear in the [four training stories](../003-microgpt-training-from-scratch/stories.txt). Of the 1,216 parameters, 40 keep their initial values because the end marker never serves as input and positions 44–47 are unused.

## Check the results

Run `python3.12 -B -m unittest -v` here to check the article’s examples and stopping rules. [Chapter 003](../003-microgpt-training-from-scratch/README.md#use-your-checkpoint-with-lesson-002) shows how to run this script with your own trained checkpoint.
