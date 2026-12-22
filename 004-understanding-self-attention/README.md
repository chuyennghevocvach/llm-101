# 004 — Understanding Self-Attention

Start with the [bigram exercise](bigram/README.md). After both `ca` and `ba` it uses the same row. Now let the model see two positions.

Can you tell `ca` from `ba` by looking at the output for `a`? Can you tell `cat` from `car` at that same position? The first comparison changes the past. The second changes only the future.

[attention.py](attention.py) runs two attention heads on a CPU with fixed numbers. It prints the four numbers at `a`. The first pair comes from head 1 and the second from head 2. There is no training, model download or text generation step.

## Run the example

Use Python 3.12 with [PyTorch](https://pytorch.org/get-started/locally/) installed. From this folder run

```sh
python3.12 attention.py
```

Compare the output with [trace.txt](trace.txt), recorded with Python 3.12.9 and PyTorch 2.15.0.

```text
cat  a  [1.60886, 0.39114, 0.39114, 1.60886]
bat  a  [-1.60886, 0.39114, -0.39114, 1.60886]
car  a  [1.60886, 0.39114, 0.39114, 1.60886]
ca   a  [1.60886, 0.39114, 0.39114, 1.60886]
```

The checks use full precision before printing. Both heads at all three positions in `cat` must agree with [PyTorch’s causal attention](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html). The first two rows must also agree across `cat`, `car` and `ca`. Switching to `bat` must flip the sign of the first number in each pair at `a`.

## Where the worksheet comes from

In `lesson_input`, each letter has a four-number vector. A 1 in the second position of (0, 1, 0, 0) selects row two of the table below. So multiplying this vector by the table gives the query, key and value for `a`. The input for `r` is the negative of the input for `t`, which gives us a different future token without adding another column to the input.

| Letter | Input | Head 1 query | Key | Value |
|---|---|---|---|---|
| `c` | (1, 0, 0, 0) | (1, 0) | (1, 1) | (2, 0) |
| `a` | (0, 1, 0, 0) | (1, 1) | (1, −1) | (0, 2) |
| `t` | (0, 0, 1, 0) | (0, 1) | (2, 2) | (10, 10) |
| `b` | (0, 0, 0, 1) | (1, 0) | (1, 1) | (−2, 0) |

In `lesson_layer`, head 2 negates the query. Both heads use the same keys and values by design. `torch.cat` places the two queries, two keys and two values side by side. PyTorch’s [linear layer](https://docs.pytorch.org/docs/main/generated/torch.nn.Linear.html) multiplies by the transpose of its weight, so we copy `table.T` into the layer. Every parameter is set explicitly.

## Find the middle row

Follow `CausalSelfAttention.forward` for `cat`. Section 5.3 of the Vietnamese article shows the calculation in one block. Here `attention_weights(q, k)` handles everything from the scores through softmax so we can check the shares before `forward` multiplies them by `v`. The article creates the mask on `x.device`. Inside the method we use `q.device` because we already have the query. Both tensors are on the same device.

1. `project` turns the input of shape `[1, 3, 4]` into `[1, 3, 12]`. Splitting the last dimension in three gives Q, K and V. Reshape each one into `[1, 3, 2, 2]` and swap the token and head dimensions. The order is now batch, head, position, component.
2. In `attention_weights`, `q @ k.transpose(-2, -1)` gives each head a 3 × 3 score table. Entry `[0, 0, 1, 0]` compares the query at `a` with the key at `c`. Its unscaled score is 2. Each key has two components, so divide the scores by √2.
3. `tril()` keeps the diagonal and the entries below it. Row 1 at `a` is `[True, True, False]`. The tilde flips that row so `masked_fill` replaces only the last score with negative infinity. Softmax runs across the source letters. The script checks that head 1 gives `c` and `a` about 80.443% and 19.557%, head 2 reverses those shares, and both give `t` exactly zero.
4. `weights @ v` gives the first head’s result at `z[0, 0, 1]`. The last transpose and reshape place the two heads side by side. The output matrix is the identity so you can read both pairs directly.

## Optional C++ comparison

[prefix.cpp](prefix.cpp) evaluates just the first head at `a` with `c` and `a` already available. With a C++17 compiler, run

```sh
c++ -std=c++17 -Wall -Wextra -pedantic prefix.cpp -o prefix
./prefix
```

The expected line is `ca   a  [1.60886, 0.39114]`. Only positions 0 and 1 enter the denominator. This small example uses direct exponentials for the two fixed scores. For general inputs use a numerically stable softmax.

## Try one change

On paper, try replacing the first key with (1, −1). The two allowed scores now tie. Each value contributes half, giving (1, 1) at `a` in `cat`. To try it in code, change the first row of `key` in `lesson_layer` and inspect `lesson_layer()(lesson_input("cat"))[0, 1, :2]`. The original numerical check in `main` should fail after this change. Restore the row before comparing with `trace.txt` again.

---

[All chapters](../README.md) · [Next · 005 — Building and Training a GPT with PyTorch](../005-building-and-training-a-gpt-with-pytorch/README.md)
