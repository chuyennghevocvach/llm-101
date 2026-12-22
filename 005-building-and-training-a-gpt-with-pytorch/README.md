# 005 — Building and Training a GPT with PyTorch

> Tom has three apples. He gives Mary one. Tom has …

You know how the sentence ends. Our character model has read 16 short stories, including one about apples. See what it writes before training it on any arithmetic.

## Build TinyGPT

From this folder, start `python3.12` with PyTorch installed. Try the first prediction in Section 2.1 before loading any trained weights.

```python
import torch
from tiny_gpt import TinyGPT

torch.set_num_threads(1)
torch.manual_seed(42)
model = TinyGPT(
    vocab_size=36, block_size=64
).eval()

tokens = torch.tensor([[10, 26, 24]])
scores = model(tokens)
p = scores[0, -1].softmax(dim=-1)

print(scores.shape)
print(f"{p[0].item():.4%}")
```

```text
torch.Size([1, 3, 36])
4.9121%
```

One passage, three letters, 36 scores per letter. The last row predicts what follows `Tom`. Column 0 gives the probability of a space after softmax. Compare it with `0.0491210` in the first row of [the training log](baseline/loss.csv).

Exit Python and run `python3.12 check_gpt.py` for the [separate causal mask check](prefix-check.md). It uses [the same architecture](tiny_gpt.py) with seed 7 and six IDs. Here `Tom` takes one ID and a period has ID 0.

## Try the frozen model

Use Python 3.12 and PyTorch. The recorded run used Python 3.12.9 and PyTorch 2.15.0 on a Mac CPU with one thread. From this folder, in an environment with PyTorch installed, run the following command.

```sh
python3.12 inference.py
```

This prints the complete JSON response without changing any files. Compare it with [the saved response](baseline/response.json). If you need PyTorch, follow the [official installation instructions](https://pytorch.org/get-started/locally/) for your platform. Only load a checkpoint from a source you trust.

| Stage | Input | Output |
|---|---|---|
| Prepare | [stories.txt](stories.txt) | [Ordered character list](baseline/vocabulary.json) and sequences in memory |
| Train | [TinyGPT](tiny_gpt.py) and training sequences | [Selected weights](baseline/model.pt) and [loss history](baseline/loss.csv) |
| Generate and score | Selected weights, character list and [request.json](request.json) | [Continuations, answers and scores](baseline/response.json) |

## 1. Prepare the data

[train.py](train.py) reads one English story per line, trims the ends, drops blank lines and removes exact duplicates, keeping the first occurrence. These 20 short stories were written for the lesson. The first 16 train the model. The final four are for validation. We keep each story intact and preserve file order.

The sorted training vocabulary contains 36 characters, including spaces, punctuation and capital letters. IDs count from zero. The fifth character in `Tom r` is the first letter of `ran`. An underscore below stands for a space.

```text
Characters   T   o   m   _   r
IDs         10  26  24   0  28
Input       10  26  24   0
Target      26  24   0  28
```

Pair the first input with the first target, the second with the second and so on. In Python, `inputs[0, 2]` is the ID of `m` and `targets[0, 2]` is 0 for the first window. In the real run each window contains 65 characters. Each story of length L contributes L − 64 windows because we advance one character at a time. No window crosses a story boundary. This gives 2,166 − 16 × 64 = 1,142 training windows and 455 − 4 × 64 = 199 validation windows.

## 2. Train a fresh model

```sh
python3.12 train.py
python3.12 inference.py run
```

The first command needs a new `run/` directory and creates it for you. It stops if that path exists. Move an earlier run aside before starting another. The second command reads your new snapshot. The supplied `baseline/` stays untouched. The example is deliberately small and evaluates all windows of a split in one call. Keep replacement files small, with at least 65 characters per story and no new validation characters.

The bundled TinyGPT model has two Transformer blocks, four attention heads per block, a width of 64 and a 64-character context. Its 108,800 parameters start from a random initialization with seed 42. Each of 1,000 AdamW updates uses 16 random windows sampled with replacement and a learning rate of 0.0003. The model returns 16 × 64 rows of 36 logits. Each row is scored against a single target ID.

At step zero and every 50 updates, the program logs average cross-entropy in nats per prediction across all windows of each split. Overlapping windows can score the same character at different context lengths. The last column separately tracks the probability of the fourth character given the first three in the first story. Here that is the space after `Tom`. This column never chooses the checkpoint.

Validation loss reached its minimum of 2.0872486 at step 950. The checkpoint includes weights, step, alphabet and context length. It does not include optimizer state for resuming training. Different systems can give different results. Use the supplied checkpoint for the comparison in Lesson 008.

## 3. Read the answers

[inference.py](inference.py) checks the ordered vocabulary against the copy in the checkpoint. It takes the highest-scoring character at each step, breaking ties by lowest ID. Each story gets 96 new characters and the model sees at most the latest 64. The two familiar openings and one new opening are qualitative checks. Read the continuation separately from the supplied prompt.

The eight arithmetic prompts form a 2 × 2 × 2 set. Change the names, the starting count or the sentence construction. Keep the trailing space in each prompt. All questions fit in 64 characters even with the eight new characters. The script supplies only the prompt to the model. It uses the expected word after generation.

Award one point if the answer starts with the exact expected English number word, ignoring case, immediately followed by a space, comma or period within the eight characters. Otherwise award zero. Always answering `two appl` would earn 4/8. Answering only `two` would earn 0/8 because the grader never sees the separator. The rule checks the first word only. It cannot tell us how the model arrived at that word.

Run `python3.12 -B -m unittest test_score` from this folder to check both replies against all eight answer keys in [request.json](request.json). The test also checks which characters can end the first word.

## 4. Preserve the comparison

Keep [the request](request.json), this scorer, the original stories and the entire `baseline/` unchanged. The saved response contains the raw eight-character answers, including trailing spaces, and the score for every question. The original model scored **0/8**. None of its answers began with a number word.

The proposed comparison in [Chapter 008](../008-how-reasoning-models-work/README.md) trains a separate copy of the step-950 model. Keep these eight questions and their answers out of training and model selection. Use the original vocabulary, prompts, greedy decoding, limits and scoring rule. Put the copy’s `model.pt` and matching `vocabulary.json` in another folder and pass its path to `inference.py`. Compare each answer with the saved baseline before comparing totals. Use separate questions for tuning and fresh tests for broader claims.

---

[All chapters](../README.md) · [Next · 006 — Inside Modern LLMs](../006-inside-modern-llms/README.md)
