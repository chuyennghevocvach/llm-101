# 004 — Bigram exercise

Only one word in [training.txt](training.txt) begins with `ba`. It’s `bar`. Why does the program print `bat`?

## Run the example

From this folder, use Python 3.12. The first two commands need only the standard library.

```sh
python3.12 count.py
python3.12 inference.py
```

To train the second table, use a Python environment with [PyTorch](https://pytorch.org/get-started/locally/) installed. The supplied files were generated on a CPU with Python 3.12.9 and PyTorch 2.15.0.

```sh
python3.12 train.py
```

Each script replaces its own output. Both tables are included so you can try either without installing PyTorch.

| Script | Reads | Writes |
|---|---|---|
| [count.py](count.py) | [training.txt](training.txt) | [counts.json](counts.json) |
| [inference.py](inference.py) | [request.json](request.json) and the selected table | [response.json](response.json) |
| [train.py](train.py) | [training.txt](training.txt) using the same pair builder | [learned.json](learned.json) |

## 1. Follow one row

The tokenizer in `training_pairs()` uses one character per token. Each saved table includes its own vocabulary, `chars`. The first character is the start and stop marker. The rest are the letters in sorted order.

```text
Character     .   a   b   c   r   t
ID            0   1   2   3   4   5
```

For `.cat.`, the IDs are `[0, 3, 1, 5, 0]`. Pairing that list with a copy starting at the second ID gives four training examples. Each word starts fresh. Both copies of `cat` count.

```python
counts = [[0] * len(chars) for _ in chars]
for current, following in pairs:
    counts[current][following] += 1
```

Each pass from `a` to `t` adds one to row 1, column 5. Open `counts.json` and find the second list under `rows`. It holds `[0, 0, 0, 0, 1, 2]`. The last two entries account for all three occurrences of `a`.

## 2. Complete a word

The supplied request starts with `ba`. The program keeps both letters for display. To make a prediction, it takes the last letter’s ID.

```python
current = chars.index(prompt[-1]) if prompt else 0
```

An empty prompt starts at row 0. The program accepts only letters from the saved vocabulary. It checks the letters but never checks whether the whole prompt appeared in training.

Python’s [random.choices](https://docs.python.org/3/library/random.html#random.choices) takes relative weights. The weights 1 and 2 give the same odds as 1/3 and 2/3. The seed restarts the random number sequence for each request, so you can repeat a draw.

| Text so far | Row | Draw with seed 0 | Result |
|---|---:|---|---|
| `ba` | 1 | 5 (`t`) | `bat` |
| `bat` | 5 | 0 (stop) | End the word |

The response records both draws in `new_ids`. Only `t` appears in `completion`. The marker counts toward `max_new_tokens`, so a limit of one gives the same text but a different `finish_reason`.

## 3. Learn the probabilities

In `train.py`, `torch.tensor(pairs).T` turns the 12 pairs into two lists of IDs, one for inputs and one for answers. All 36 scores start at zero. Each update uses all 12 pairs.

```python
scores = logits[inputs]
loss = cross_entropy(scores, targets)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

The first line collects 12 rows of six scores each. Three rows come from the same six parameters for `a`. The loss averages the penalties over all 12 targets. Gradients from the three uses of row 1 add together before the optimizer updates that row.

The first update raises the score for `a` followed by `t` to 0.125. After 500 updates at a learning rate of 1, the script applies softmax across the columns of each row. It saves probabilities for inference, so `inference.py` can use the same sampling loop for both models. The file contains no optimizer state.

| After `a` | Counted | Learned, rounded |
|---|---:|---:|
| `r` | 1/3 | 0.327752 |
| `t` | 2/3 | 0.661158 |
| Each of `.`, `a`, `b`, `c` | 0 | 0.002772 |

Change `model` in the request to `learned.json` and run inference again. To inspect the small differences, compare the rows in the two files. A single sampled word can be identical even when the probabilities differ.

## 4. Change one thing at a time

Use `counts.json` and restore the original request between checks. Run `python3.12 inference.py` after each change.

| Change | What to look for |
|---|---|
| Set `prompt` to `ca` | Same continuation, different full word |
| Set `seed` to 1 | Same row, different draw, giving `bar` |
| Set `max_new_tokens` to 1 | The limit stops generation before it draws the period |

Finally, try replacing the three lines with `cat`, `car`, `bat`. Run `python3.12 count.py` again. Each pair occurs just as often as before. To see a change, the model would need a way to keep the letter before `a`. Restore `cat`, `cat`, `bar` and rerun the first two commands.
