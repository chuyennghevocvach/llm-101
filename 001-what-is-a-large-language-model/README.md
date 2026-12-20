# 001 — What Is a Large Language Model?

> I was thirsty. I went to the kitchen to get a …

Why does the model pick *glass* over *bottle*? This example uses a small table of counts. Three of the four training passages continue with *glass*, so the program chooses it and looks up the next token. You can follow every prediction in the saved files.

## Run the kitchen example

Use Python 3.12. The three scripts use only the standard library. If you already have a checkout, skip the clone command.

```sh
git clone https://github.com/chuyennghevocvach/llm-101.git
cd llm-101/001-what-is-a-large-language-model
python3.12 tokenizer.py
python3.12 train.py
python3.12 inference.py
```

The last command prints the completed sentence.

> I was thirsty. I went to the kitchen to get a glass of water.

Each script replaces its own output file. You can open the supplied files before running anything.

| Script | Reads | Writes |
|---|---|---|
| [tokenizer.py](tokenizer.py) | [training.txt](training.txt) | [tokenizer.json](tokenizer.json) |
| [train.py](train.py) | Training text and vocabulary | [model.json](model.json) |
| [inference.py](inference.py) | Vocabulary, model and [request.json](request.json) | [response.json](response.json) |

## 1. Give each token an ID

Section 2 of the article counts ten passages by hand. [training.txt](training.txt) contains only the four that start with *I was thirsty*. Each line is a separate passage. The first and last lines are identical, so they each contribute a vote during training.

In [tokenizer.py](tokenizer.py), `tokenize` keeps a leading space with the word that follows it and separates punctuation. The script adds each new piece to a list. Its position in the list, starting at zero, is its token ID. The four passages give us 16 distinct pieces.

Here’s how `encode` looks up the 12 tokens in the prompt. A middle dot represents a space.

```text
 I  ·was  ·thirsty  .  ·I  ·went
 0     1         2  3   4      5

·to  ·the  ·kitchen  ·to  ·get  ·a
  6     7         8    6     9  10
```

The first `I` has ID 0. The second `·I` has ID 4 because of its leading space. Both copies of `·to` have ID 6. These numbers belong to this vocabulary.

## 2. Count what follows each sequence

In [train.py](train.py), each passage starts a fresh sequence. At each position, the IDs before it form the **context**. The ID at that position is the answer we want to count.

```python
context = tuple(ids[:position])
next_id = ids[position]
counts[context, next_id] += 1
```

At position 2 the context is `(0, 1)` (*I was*) and the next ID is `2` (*thirsty*). A tuple lets us use the sequence as part of a dictionary key. All four lines begin the same way, so this pair gets four votes.

At position 12 the answers split. Find the two rows in [model.json](model.json) with the same 12 IDs from step 1. One has `next_id` 11 (`" glass"`) and a count of 3. The other has ID 14 (`" bottle"`) and a count of 1.

## 3. Generate one token at a time

[request.json](request.json) supplies the prompt, the model filename, the choice of greedy decoding and a limit of four new tokens. [inference.py](inference.py) loads the saved counts and vocabulary. It can now run without the training text.

In `generate`, `context` starts with the prompt IDs. The empty list `new_ids` will hold only the continuation. Here’s the loop from the script, with the comments omitted.

```python
context = prompt_ids.copy()
new_ids: list[int] = []
finish_reason = "max_new_tokens"

for _ in range(limit):
    votes = model.get(tuple(context))
    if not votes:
        finish_reason = "no_match"
        break

    next_id = max(votes, key=votes.get)
    new_ids.append(next_id)
    context.append(next_id)
```

The first lookup returns `{11: 3, 14: 1}`. The keys are IDs and the values are counts. `max` compares the counts and returns the winning ID, 11. This is **greedy decoding**. A tie goes to the first candidate seen for that context during training.

Why append the same ID twice? `new_ids` records what the model wrote. Adding 11 to `context` makes the next lookup include *glass*. The full sequence must match, even though the table shows only the last few words.

| Text ends in | Votes | Chosen ID | Piece |
|---|---|---:|---|
| get a | glass (3), bottle (1) | 11 | `" glass"` |
| get a glass | of (3) | 12 | `" of"` |
| a glass of | water (2), milk (1) | 13 | `" water"` |
| glass of water | period (2) | 3 | `"."` |

In [response.json](response.json), `new_ids` is `[11, 12, 13, 3]`. The tokenizer’s `decode` function joins those pieces to get `" glass of water."` (`completion`). The space before *glass* lets us append the result directly to the prompt to get `full_text`.

Consider the shorter prompt `I went to the kitchen to get a`. All its tokens are familiar, but no training passage starts that way. The script stops with `no_match` and leaves the prompt unchanged. It never drops words to find a shorter match.

If the model runs out of matches partway through, it keeps the tokens already generated. An unknown token stops the process earlier, when the tokenizer tries to encode the prompt.

## Two ways to get a bottle

**Change the prompt.** In [request.json](request.json), add ` bottle` after `a` and set `max_new_tokens` to `3` so the model stops at the period. Run only `python3.12 inference.py`. You supplied *bottle*, so the generated IDs are `[12, 13, 3]` for `" of water."`. The votes for the original prompt are still three to one in favor of *glass*.

**Change the training examples.** Restore the original prompt ending in `a` and the limit of `4`. Append three copies of the second line to [training.txt](training.txt), giving you seven lines. Every token is already in the vocabulary, so run just these two commands.

```sh
python3.12 train.py
python3.12 inference.py
```

This time *bottle* wins four votes to three. The printed sentence is the same, but the model generated *bottle* itself. Look for `[14, 12, 13, 3]` in the response.

To restore the example, remove the three lines you added and run those two commands again. [model.csv](model.csv) is a reference for the original four passages. The scripts read and write JSON, so the CSV stays unchanged.

For a shorter answer, set `max_new_tokens` to `2` in the original request and run only `python3.12 inference.py`. The sentence stops at *a glass of*.

## Next lesson

In [lesson 002](../002-microgpt-inference-from-scratch/README.md), a small Transformer completes names one letter at a time. You can run the trained Transformer directly from that folder.
