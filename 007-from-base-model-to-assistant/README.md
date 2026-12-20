# 007 — From Base Model to Assistant

> Turn off the kitchen light.

You can answer that request incorrectly and still get the first four tokens of the reply right. Find the fifth one, then change the odds of picking it.

This is a **Python 3.12** exercise using the standard library. Run it from this directory. No model download is needed.

```sh
python3.12 trace.py
```

[trace.py](trace.py) rewrites [mask.csv](mask.csv) in this folder and prints the calculation recorded in [step.json](step.json). To keep your result separate, run `python3.12 trace.py > my-step.json`.

## 1. Read the example

[example.json](example.json) contains a shortened prompt, a target reply and an alternative. Its prompt ends with the newline after `assistant`. The two replies are separate possible continuations. We only append the target for supervised training.

The file includes token IDs and the small subset of the vocabulary needed to decode them. They come from the [SmolLM2-135M-Instruct tokenizer](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json) with special tokens recognized and no additional tokens inserted. The role markers follow the [chat template](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/tokenizer_config.json). The IDs describe the supplied text. They are not a record of a model run.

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

Read each label alongside the input **one row above it**. Position 26 holds a newline, ID 198. The model uses the text through that newline to predict position 27, ID 39428. The target at position 50 is the closing marker, ID 2. Count 50 − 26 = 24 targets.

## 3. Try a single update

The replies start with IDs `39428 591 293 25535`. After 26 prompt tokens and four shared tokens, we reach position 31. The target is `turn` (20589) and the alternative begins with `un` (419).

For this calculation only, give those two pieces adjustable scores of 0 and ln(3). Take the exponential of each score and divide by their sum. This gives the target 1/(1 + 3) = 0.25. Its loss is −ln(0.25) = 1.386294.

For [softmax followed by cross-entropy](https://cs231n.github.io/neural-networks-case-study/), the gradient of a score is its probability minus 1 for the correct token, or just its probability otherwise. The two gradients are −0.75 and +0.75. Subtract each gradient from its score once, using a learning rate of 1.

The target now has probability 0.599021 and loss 0.512459. Try replacing `math.log(3)` with `0.0` in a copy. What probability do you expect before the update?

The other token makes the arithmetic easy to follow. The target alone tells the exercise which answer to reward. A real training run scores the full vocabulary at every supervised position and propagates the error back through the network. This exercise does not train SmolLM2 or implement preference tuning.

---

[All chapters](../README.md) · [Next · 008 — How Reasoning Models Work](../008-how-reasoning-models-work/README.md)
