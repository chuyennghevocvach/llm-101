# 008 — How Reasoning Models Work

Start with [Sam’s four answers](apples.json). Sam gives away two of his five apples and gets one back. That leaves three, then four. All four proposed answers are written by hand.

## 1. Run the two graders

From this folder, use Python 3.12. The first exercise uses only the standard library.

```sh
python3.12 -B apples.py
```

Compare the output with [scores.txt](scores.txt). For `two then four`, the last word earns a point. Checking the whole reply gives zero because Sam had three apples after the first move. The program takes the counts from the numeric fields in [apples.json](apples.json).

The strict rewards are 1, 0, 0 and 0. Subtract the mean (0.25) and divide by the population standard deviation (about 0.433). The first reply gets **+1.73** and each other reply gets **−0.58**. Identical rewards give zero advantages. Try `advantages([1, 1, 0, 0])` from [apples.py](apples.py) to see the last-word grader give the second reply +1 instead.

That’s as far as the program goes with Group Relative Policy Optimization (GRPO). The article’s clipping and weight update are worked examples. The last four lines slice the known answer at different character limits, including both spaces.

## 2. Check the practice sheet without training

[practice.json](practice.json) contains four demonstrations. The first prompt uses 45 characters. The answer `three then four` adds 15. Shifting by one gives 59 positions. At position 44 the final prompt space predicts `t`. The two one-word answers in this file are `four` and `five`, with no trailing space.

For Section 7, [balanced_practice()](fine_tune.py) builds a separate list in memory. Each of four answers appears eight times across two starting counts, two name pairs and both sentence patterns. In `"two "` the final space is a fourth target. The longest example needs 56 positions.

With Python 3.12 and PyTorch available, run this check from the Chapter 008 folder. Keep [Chapter 005](../005-building-and-training-a-gpt-with-pytorch/README.md) alongside it. The list in `vocabulary.json` is already in ID order. Changing that order would assign the learned weights to the wrong characters.

```python
import json
from pathlib import Path

from fine_tune import balanced_practice, training_pair

folder = Path("../005-building-and-training-a-gpt-with-pytorch/baseline")
alphabet = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
demo = json.loads(Path("practice.json").read_text(encoding="utf-8"))[0]
inputs, targets = training_pair(demo, alphabet, 64)
print(len(inputs), alphabet[inputs[44]], alphabet[targets[44]], sep="|")  # 59| |t

pairs = [training_pair(row, alphabet, 64) for row in balanced_practice()]
print(len(pairs), max(len(inputs) for inputs, _ in pairs))  # 32 56
```

## 3. Compare the original with a trained copy

From the same folder, run the following command. It **trains only a copy** in memory and prints the comparison. It writes no checkpoint. Use the trusted [Chapter 005 baseline](../005-building-and-training-a-gpt-with-pytorch/baseline) included in this checkout. You don’t need to rerun Chapter 005 training.

```sh
python3.12 -B compare.py
```

1. [compare.py](compare.py) loads the step 950 checkpoint on one CPU thread with `weights_only=True`. It checks the 64-character context and the exact order of all 36 characters. It regenerates the [eight held-out replies](../005-building-and-training-a-gpt-with-pytorch/baseline/response.json) and checks each raw reply and score against the saved **0/8** baseline before training.
2. With seed 42, [fine_tune_copy](fine_tune.py) makes an independent copy and takes one AdamW step per row at a learning rate of 0.0001. That’s 32 updates in the order returned by `balanced_practice()`, with no shuffling or early stopping. The program checks every original tensor against the checkpoint. The four demonstrations in `practice.json` stay out of this run.
3. Both models get the same [prompts](../005-building-and-training-a-gpt-with-pytorch/request.json), down to the final space. [Chapter 005’s generator and scorer](../005-building-and-training-a-gpt-with-pytorch/inference.py) pick the most likely character eight times and check the first word. Quotes make the space at the end of `'can the '` visible.

Read the two columns separately. **number** counts a first word from *zero* through *nine* followed by a space, comma or period within the eight characters. **correct** requires the expected word with the same boundary. Both ignore case. For a target of *two*, `two appl` earns both points, `three ap` earns only the format point and `twoapple` earns neither. Only **correct** counts toward the Chapter 005 score.

The output describes your local run. Different PyTorch versions or hardware can change a prediction. If the original replies differ, the script stops before training. Eight questions where everyone gives away one apple cannot establish general subtraction ability. Keep these questions and their paraphrases out of training and model selection. The overlap check ignores case and surrounding whitespace, so review paraphrases separately. Test different output budgets in a separate experiment. For a study, retain the practice order, settings, software versions, both models and the raw replies, including any failures or cutoffs. This exercise discards the copy when it exits.

## Tiếng Việt

Trong thư mục bài 008, chạy `python3.12 -B apples.py` rồi đối chiếu với [bảng điểm](scores.txt). Bốn câu trả lời trong [apples.json](apples.json) là ví dụ viết tay. Cột đầu chỉ chấm chữ cuối, cột kế chấm cả câu. Cột advantage tính theo cách chấm thứ hai. Phần cuối cắt câu mẫu theo số ký tự cho phép, kể cả khoảng trắng.

Nếu đã có PyTorch và thư mục bài 005 nằm cạnh bài 008, chạy `python3.12 -B compare.py`. Chương trình kiểm tra lại tám câu trả lời của bản gốc ở bước 950, rồi cho bản sao học 32 câu riêng, mỗi câu một lần. Bốn ví dụ trong [practice.json](practice.json) chỉ dùng để minh họa cách tính loss. Cột `number` cho biết câu trả lời có mở đầu bằng một trong mười chữ từ *zero* tới *nine* hay không. Cột `correct` mới là điểm theo cách chấm của bài 005. Chương trình in từng cặp câu trả lời rồi bỏ bản sao khi chạy xong.

---

[All chapters](../README.md) · [Next · 009 — Evaluating Language Models](../009-evaluating-language-models/README.md)
