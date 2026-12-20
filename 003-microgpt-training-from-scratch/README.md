# 003 — MicroGPT — Training from Scratch

Train a small character model on [names.txt](names.txt), the file [Andrej Karpathy’s MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/#dataset) reads from [makemore](https://github.com/karpathy/makemore/blob/master/names.txt). Start with the first name, `emma`. How can the same letter `m` contribute to two different predictions?

## Run the example

From the root of this repository, use Python 3.12 and the standard library. The dataset is included. No download or existing checkpoint is needed.

```sh
cd 003-microgpt-training-from-scratch
python3.12 -B train.py
```

Compare the output with [the recorded run](training.txt). Each run starts with random weights, replaces the three files in this chapter’s `model/` folder, reloads them, scores `emma` again and samples ten names. Keep a copy of an earlier run if you need it. The checkpoint includes the dimensions in `config.json`, character IDs in `tokenizer.json` and nine matrices in `weights.json`. It omits the optimizer state.

For one pass through the entire file, run the following command from this chapter’s directory. It replaces the shorter run’s checkpoint.

```sh
python3.12 -B train.py --steps 32033
```

## What the program reads

The [upstream file](https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt) contains 32,033 rows, 29,494 distinct spellings and 26 lowercase letters. Each row is a separate name, 2–15 letters long. Keep the repeated spellings. The last row has no trailing newline. The file’s SHA-256 is `0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d`. See the [upstream license](LICENSE.makemore).

The 1,000-step example keeps the first row in place for the walkthrough and shuffles the rest with seed 42. One row gives one update. We take up to 128 distinct spellings from the remaining rows, skipping any spelling used for training. The same held-out names are scored before and after training. A full pass uses every row, so it has no held-out score.

Karpathy shuffles the whole file. Our implementation uses a smaller Transformer, one head of width 8, a hidden width of 16 and 16 positions. The nine tables hold 1,072 weights. The dataset is identical, but the order, weights, optimizer settings and generated samples differ. [Chapter 002](../002-microgpt-inference-from-scratch/README.md) includes a copy of this chapter’s default 1,000-step checkpoint. From this directory, run `python3.12 -B ../002-microgpt-inference-from-scratch/inference.py model` to try the checkpoint you just trained.

## Follow one update

[train.py](train.py) maps `a` through `z` to IDs 0–25. The same boundary token, ID 26, begins and ends a name. The longest name needs 16 input positions, including the start token. The closing boundary is the last target.

```text
Input    26   4  12  12   0
Target    4  12  12   0  26
```

1. `forward` in [microgpt.py](microgpt.py) returns five rows of 27 probabilities for `emma`. A row can see only its input and earlier inputs.
2. `name_loss` reads the target probability in each row, takes its negative natural logarithm and averages the five penalties.
3. `backward` accumulates the slopes from both uses of `m`. The first entry in token row 12 has a gradient of −0.371867907.
4. `Adam.update` uses a learning rate of 0.02, decay factors 0.9 and 0.99, and a denominator offset of 1e-8. It clears the gradients and keeps both running averages. The first entry moves from 0.122694155 to 0.142694154.

### Try one update without saving a model

Start Python in the Chapter 003 folder. Follow the same number through the forward pass, the backward pass and the update. This example changes only the weights in memory.

```python
from train import Adam, initialize, name_loss

weights = initialize()
adam = Adam(weights)
entry = weights["token"][12][0]  # First number shared by the two m's.
loss = name_loss("emma", weights)
print(f"Before   weight={entry.data:.9f}  loss={loss.data:.9f}")

loss.backward()
print(f"Gradient {entry.grad:+.9f}")  # Read before Adam clears it.
adam.update()

loss = name_loss("emma", weights)
print(f"After    weight={entry.data:.9f}  loss={loss.data:.9f}")
```

```text
Before   weight=0.122694155  loss=3.483277092
Gradient -0.371867907
After    weight=0.142694154  loss=2.933239609
```

The negative gradient tells us that increasing this entry a little would lower the loss if every other weight stayed fixed. Adam updates all the weights together. The last line measures the effect of the whole update.

## Check the slope

In a Python 3.12 session started from this directory, try changing one weight at a time. This check writes no files.

```python
from train import initialize, name_loss

weights = initialize()
weight = weights["token"][12][0]
start = weight.data
for change in (-0.0001, 0, 0.0001):
    weight.data = start + change
    print(f"{change:+.4f}  {name_loss('emma', weights).data:.12f}")

weight.data = start
name_loss("emma", weights).backward()
print(weight.grad)
print(weights["position"][2][0].grad + weights["position"][3][0].grad)
```

The last two lines agree to floating-point precision. Adding the slopes of the two position entries works because the input at each position is the sum of one character row and one position row.

## Check the second m

For `emma`, position 3 supplies the second m. It can influence the predictions of a at position 3 and the end marker at position 4. Here is the calculation behind the chain rule example. Initialize again for each prediction so the two derivatives stay separate.

```python
from train import initialize, tokens
from microgpt import forward

ids = tokens("emma")
for position in (3, 4):
    weights = initialize()
    rows = forward(ids[:-1], weights)
    p = rows[position][ids[position + 1]]
    p.backward()
    slope = weights["position"][3][0].grad
    print(position, f"{slope:+.9f}", f"{-slope / p.data / len(rows):+.9f}")
```

The second column measures how the probability changes. The third includes the derivative of the penalty, `-1 / p`, and the factor `1 / 5` for the mean.

```text
3 +0.010850784 -0.061782188
4 +0.000290475 -0.002804728
```

Add the two unrounded contributions to get −0.064586917. The first m contributes −0.307280990. Both uses of the same letter affect the weight update.

## What happened to the second m?

Compare the three traces of `emma` in [training.txt](training.txt). In each one, find `em -> m`. The model has seen the first m and we’re checking the probability it gives the next one.

| When | Probability of m after em | Mean loss on emma |
| --- | ---: | ---: |
| Before training | 3.62% | 3.483277 |
| After the first update | 6.29% | 2.933240 |
| Reloaded after 1,000 updates | 1.51% | 2.951153 |

The first update favors another m. The next 999 names also change the shared weights. By the end, the second m gets a lower probability than it did at the start. The other four predictions also contribute to the mean loss. To check the final five probabilities, compare the reloaded trace with `Score emma` in [Chapter 002’s example](../002-microgpt-inference-from-scratch/example.txt).

## How did the model do on other names?

Each progress line averages the loss on the most recent block of up to 100 names, each scored before its update. The held-out measurements use fixed weights and give each name equal weight. In the recorded 1,000-step run, loss on the same 128 unseen names fell from 3.361112 to 2.499901.

Sampling starts at ID 26 and draws one token at a time from the predicted probabilities, with a fresh random generator seeded at 42. The first five samples were `maierl`, `bhailaly`, `dnsatoni`, `iadtkto` and `zently`. A closing 26 stops the sample. An ellipsis indicates that the 16-position limit was reached first.

## Run the tests

```sh
python3.12 -B -m unittest -v
```

[The tests](test_training.py) verify the dataset, the split, next-token targets, gradients, the first update, training in a temporary folder and a checkpoint reload.

[All chapters](../README.md) · [Next · 004 — Understanding Self-Attention](../004-understanding-self-attention/README.md)
