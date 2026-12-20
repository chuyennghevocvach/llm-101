# 002 — MicroGPT — Inference from Scratch

Give MicroGPT `em` and it writes `emili`. Give it all of `emma` and it adds two more letters, giving `emmani`. Why didn’t it stop at the a?

From the repository root, run the following with Python 3.12. The standard library and this folder are enough.

```sh
cd 002-microgpt-inference-from-scratch
python3.12 -B inference.py
python3.12 -B -m unittest -v
```

Compare your output with [example.txt](example.txt). The [supplied checkpoint](model/) is a copy of the default 1,000-update run in [Chapter 003](../003-microgpt-training-from-scratch/README.md). It was trained on 1,000 rows from [Karpathy’s names.txt](../003-microgpt-training-from-scratch/names.txt). You can run inference without the training data.

## Follow one prediction

From this directory, try the following in Python. [inference.py](inference.py) adds the start marker. [microgpt.py](microgpt.py) returns one row per input and one column per possible next token.

```python
from inference import MODEL_DIR, encode, predict
from microgpt import load_model

alphabet, weights = load_model(MODEL_DIR)
for prefix in ("em", "emm", "am"):
    ids = encode(prefix, alphabet)
    row = predict(ids, weights)
    print(prefix, ids, f"i {row[8]:.2%}", f"m {row[12]:.2%}")
```

```text
em [26, 4, 12] i 25.07% m 1.51%
emm [26, 4, 12, 12] i 31.17% m 1.27%
am [26, 0, 12] i 24.83% m 1.54%
```

The [tokenizer](model/tokenizer.json) assigns IDs 0–25 to a–z. ID 26 starts a name and ends it when selected. The [configuration](model/config.json) specifies a single attention head, 16 input positions and a width of eight. The [nine weight tables](model/weights.json) contain 1,072 numbers.

Read `em [26, 4, 12]` from left to right. The start marker takes position 0, e takes position 1 and m takes position 2. In the last row, column 8 gives the chance of i. Column 12 gives the chance of another m. Replacing e with a leaves the final m in place and changes the chance of i from 25.07% to 24.83%.

Pause in `forward` at `position == 2` for `em`. Follow the first entry through the two updates, then look at the scores for i and m. Each line uses the unrounded values.

| Variable | Calculation |
| --- | --- |
| `start` | Token row 12 plus position row 2 gives 0.295861 − 0.517469 ≈ −0.221608. |
| `hidden` | Add the attention update of −0.535419 to get −0.757026. |
| `wide` | Of 16 entries, only index 13 survives ReLU with 0.674628. |
| `final` | Add the network update of −0.223070 to get −0.980096. |
| `scores` | Normalize the vector and use all eight entries. The scores for i and m are 1.962738 and −0.845314. |

## Why does the same input give two answers?

Look for these lines in [example.txt](example.txt). Each `p` is the probability of the choice on the right given the letters on the left.

| Prefix | Greedy choice | Scoring the spelling `emma` |
| --- | --- | --- |
| `em` | i, 25.07% | m, 1.51% |
| `emma` | n, 18.77% | stop, 4.56% |

To step through both decisions, run this in the Chapter 002 folder.

```python
from inference import MODEL_DIR, generate, score
from microgpt import load_model

alphabet, weights = load_model(MODEL_DIR)
for prefix in ("em", "emma"):
    print(generate(prefix, alphabet, weights, trace=True))

probability = score("emma", alphabet, weights)
print(f"{probability:.12f}")
```

`score("emma", alphabet, weights)` follows the supplied spelling. Each row sees only the input so far, so a single pass supplies all five probabilities. The first four multiply to about 0.000008564, the chance of starting with `emma`. Multiplying once more by 0.04560235 for the stop gives about 0.000000391 for exactly `emma`.

`generate("em", alphabet, weights)` picks the highest probability each time. Pass `random.Random(42)` as the fourth argument to sample instead. To reproduce Chapter 003’s ten samples, start each name with an empty prefix and reuse one random generator across the ten calls. An ellipsis means the 16 input positions ran out before the model chose to stop.

## Check the hand count

In a fresh Python session **from the Chapter 003 folder**, use the trainer’s own split. This only reads the dataset.

```python
from collections import Counter
from train import DEFAULT_STEPS, HERE, read_names, split_names

training, _ = split_names(read_names(HERE / "names.txt"), DEFAULT_STEPS)
matches = [name for name in training if name.startswith("em")]
print(len(matches), matches)
print(Counter(name[2:3] for name in matches))
```

Of 13 names, three continue with m and two with i. The model shares its weights across all 1,000 training names, so its probabilities can differ from these counts.

## Use your own Chapter 003 run

After running the [trainer](../003-microgpt-training-from-scratch/train.py), use its output directly from this folder.

```sh
python3.12 -B inference.py ../003-microgpt-training-from-scratch/model
```

Compare the five `Score emma` probabilities with `Reloaded after step 1000` in [training.txt](../003-microgpt-training-from-scratch/training.txt). The default run should match [example.txt](example.txt). Changing the number of training steps changes the predictions. The bundled copy stays fixed so you can always repeat the article.

[All chapters](../README.md) · [Next · 003 — Training from Scratch](../003-microgpt-training-from-scratch/README.md)
