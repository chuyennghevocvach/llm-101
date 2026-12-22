# 007 — From Base Model to Assistant

> Turn off the kitchen light.

You can answer that request incorrectly and still get the first four tokens of the reply right. Find the fifth one, then change the odds of picking it.

This is a **Python 3.12** exercise using the standard library. Run it from this directory. No model download is needed.

```sh
python3.12 trace.py
```

[trace.py](trace.py) rewrites [mask.csv](mask.csv) in this folder and prints the calculation recorded in [step.json](step.json). To save the printed numbers, run `python3.12 trace.py > my-step.json`. This still rewrites `mask.csv` and leaves `step.json` alone.

## 1. Read the example

[example.json](example.json) contains a shortened prompt, a target reply and an alternative. Its prompt ends with the newline after `assistant`. The two replies are separate possible continuations. Only the target goes into the supervised example in `mask.csv`.

The file includes token IDs and the small subset of the vocabulary needed to decode them. They come from the [SmolLM2-135M-Instruct tokenizer](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json) with special tokens recognized and no additional tokens inserted. The role markers follow the [chat template](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/tokenizer_config.json). The IDs describe the supplied text. The application in Section 1 used a longer prompt with nine examples, so position 31 belongs to the shortened exercise.

To check the IDs independently, use the matching tokenizer file and Hugging Face Tokenizers 0.21.4 in an environment where you already have them. This optional check is separate from the exercise.

```python
import json
from pathlib import Path
from tokenizers import Tokenizer

example = json.loads(Path("example.json").read_text(encoding="utf-8"))
tokenizer = Tokenizer.from_file("tokenizer.json")
for key in ("prompt", "target", "alternative"):
    assert tokenizer.encode(example[key], add_special_tokens=False).ids == example[key + "_ids"]
```

## 2. Find the first prediction that counts

Open the CSV in a spreadsheet. Count from 1 in the **position** column. A printed `\n` stands for one newline. The `input_id` column keeps all 50 tokens. The `label` column replaces the first 26 IDs with `-100`, the value [Transformers ignores](https://huggingface.co/docs/transformers/en/model_doc/llama#transformers.LlamaForCausalLM) when scoring targets.

Read each label alongside the input **one row above it**. In Python, pair `inputs[i]` with `labels[i + 1]`. Position 26 holds a newline, ID 198. The model uses the text through that newline to predict position 27, ID 39428. The target at position 50 is the closing marker, ID 2. Count 50 − 26 = 24 targets.

## 3. Try a single update

The replies start with IDs `39428 591 293 25535`. After 26 prompt tokens and four shared tokens, we reach position 31. The target is `turn` (20589) and the alternative begins with `un` (419).

The original model probabilities are unavailable. For this exercise we invent two scores, 0 and ln(3), and adjust them directly. Take the exponential of each score and divide by their sum. This gives the target 1/(1 + 3) = 0.25. Its loss is −ln(0.25) = 1.386294.

For [softmax followed by cross-entropy](https://cs231n.github.io/neural-networks-case-study/), the gradient of a score is its probability minus 1 for the correct token, or just its probability otherwise. The two gradients are −0.75 and +0.75. Subtract each gradient from its score once, using a learning rate of 1.

The target now has probability 0.599021 and loss 0.512459. Try replacing `math.log(3)` with `0.0` in a copy. What probability do you expect before the update?

The other token makes the arithmetic easy to follow. The target alone tells the exercise which answer to reward. A real training run scores the full vocabulary at every supervised position and propagates the error back through the network. This exercise does not train SmolLM2 or implement preference tuning.

## 4. Check the 30 written requests

The first request in [requests.json](requests.json) is “Turn **on** the kitchen light.” At the top of this page we asked the model to turn it **off**. That was a separate run. Keep it out of the count.

Each row gives you an ID, the exact text and the expected reply. Count the rows whose expected intent is `clarify` or `unsupported`. That leaves 30 − 4 − 10 = 16 supported requests. Run [score.py](score.py) from this directory to check the split and the arithmetic in Section 6.1.

```sh
python3.12 -B score.py
```

### What the application recorded

[reported.json](reported.json) contains **aggregate counts only** from the December 10, 2026 text evaluation of SmolLM2-135M-Instruct Q8_0 with the full prompt. The original file of 30 individual replies is unavailable. We can check how the totals fit together, but we cannot tell which requests the model missed or independently rescore that run.

| Check | Reported result |
| --- | ---: |
| Valid replies | 30/30 |
| Correct intent | 17/30 |
| Exact intent and arguments | 15/30 |
| Supported requests with correct intent | 7/16 |
| Supported requests with correct arguments | 5/16 |
| Correct clarifications | 0/4 |
| Correct rejections of unsupported requests | 10/10 |

The three groups give us 7 + 0 + 10 = 17 correct intents. A valid `clarify` or `unsupported` reply must have empty arguments. All ten correct rejections therefore count as exact matches. That leaves **15 − 0 − 10 = 5 exact matches out of 16 supported requests**. The report also lists five correct argument objects. The two counts happen to agree here. A reply can name the right device and still switch it on instead of off.

### Score your own replies

Give the script one JSON object keyed by the IDs in `requests.json`. Use each ID once. Its value is the reply with just `intent` and `arguments`, or `null` if the model failed. Keep the answer key out of the model input.

For a quick check, copy the answer key into a new file. This gives a perfect score by construction. These are **practice answers**, with no model involved. The command creates `practice.json` once and refuses to overwrite it.

```sh
python3.12 -B - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("requests.json").read_text(encoding="utf-8"))
answers = {row["id"]: row["expected"] for row in rows}
with Path("practice.json").open("x", encoding="utf-8") as output:
    json.dump(answers, output, indent=2)
PY
python3.12 -B score.py practice.json
```

In `practice.json`, change only the device in `on-kitchen` to `garage_light`. Run the last command again. The garage light is a real option, so all 30 replies still pass validation. The intent is still right, but only 29 replies match exactly. Now try `room_sensor`. You cannot switch a temperature sensor on, so the reply fails validation and loses the intent point too.

Replace `practice.json` in the scoring command with your own file to grade a new set of predictions. The script matches IDs regardless of order. It rejects incomplete files and duplicate keys. Invalid replies stay in the denominator. It checks the supplied JSON and device rules offline. It never runs the requests or checks inference timeouts.

---

[All chapters](../README.md) · [Next · 008 — How Reasoning Models Work](../008-how-reasoning-models-work/README.md)
