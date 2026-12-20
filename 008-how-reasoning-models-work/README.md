# 008 — How Reasoning Models Work

Start with [Sam’s four answers](apples.json). Sam gives away two of his five apples and gets one back. That leaves three, then four. All four proposed answers are written by hand.

## 1. Run the two graders

From this folder, use Python 3.12. The first exercise uses only the standard library.

```sh
python3 apples.py
```

Compare the output with [scores.txt](scores.txt). The first grader checks the last word. The second checks the full text, including the order and the word “then”. “Two then four” gets a point from the first and zero from the second. The advantage column uses the second grader’s scores. For a group of identical scores, the example returns zero advantages.

Try changing the second answer to `three then four` in a copy of the JSON file. With two correct answers in four, the mean becomes 0.5 and the advantages become +1, +1, −1, −1. If you edit the numbers, keep the story and numeric fields in sync. The program uses the numbers directly, not a parser for English.

The last lines show prefixes of known text. Spaces count. This exercise calculates rewards and advantages without sampling a model or implementing a GRPO optimizer.

## 2. Prepare the supervised training copy

[practice.json](practice.json) contains four illustrative practice pairs. The first is a shorter version of Sam’s story. Each prompt ends in a space. Including the answer and shifting by one, the longest training input fits the 64 positions in lesson 005’s default configuration. [fine_tune.py](fine_tune.py) is an optional PyTorch helper for an existing character model. This folder does not include a story checkpoint, a substitute vocabulary or any measured TinyGPT scores.

Use the [model and evaluation setup from lesson 005](../005-building-and-training-a-gpt-with-pytorch/README.md) and its [frozen baseline](../005-building-and-training-a-gpt-with-pytorch/baseline/response.json). Before training, check for paraphrases of the held-out questions and reserve them for evaluation. The helper can detect duplicate prompt strings after trimming and case folding. It cannot detect a paraphrase or a mismatch in a prompt template. Check the requested answer format and any end marker against the original task. These short examples use no extra stop token.

The helper expects a PyTorch module that takes a batch of character IDs and returns a tensor of scores with shape `[batch, time, vocabulary]`. This matches [TinyGPT from lesson 005](../005-building-and-training-a-gpt-with-pytorch/tiny_gpt.py). Pass the original character-to-ID dictionary and the model’s actual context length. A missing character or an overlong example stops preparation. Keep the vocabulary unchanged.

In the Python session that loaded the original model, use the existing objects in place of the names below.

```python
import json
from pathlib import Path

from fine_tune import fine_tune_copy

practice = json.loads(Path("practice.json").read_text(encoding="utf-8"))
candidate = fine_tune_copy(
    baseline, vocabulary, practice, set(held_out_prompts), baseline.block_size
)
```

The helper makes an independent copy and takes one optimizer step per example, using AdamW with a learning rate of 0.0001. Those settings are illustrative. At the last character of the prompt, the next target is the first character of the answer. All earlier targets are ignored. The copy returns in evaluation mode. No files are written.

## 3. Compare answers in pairs

Keep the frozen model and its saved answers. Use lesson 005’s original evaluation routine on the copy, with exactly the same held-out variants, prompts, decoding settings, random seeds where applicable, output limit and scoring rule. Save the raw answer and stop reason beside each score. Review the cases that changed in both directions, including any failed generations.

For the separate budget comparison, hold the checkpoint fixed, change only the maximum number of generated characters and record time, cutoffs and accuracy. The two-count grader above is specific to Sam’s exercise. It must not replace the original scorer.

## Tiếng Việt

Chạy `python3 apples.py` trong thư mục này rồi đối chiếu với [bảng điểm](scores.txt). Bốn câu trả lời trong [apples.json](apples.json) là ví dụ viết tay. Cột đầu chỉ chấm chữ cuối, cột kế chấm cả câu. Cột advantage tính theo cách chấm thứ hai. Phần cuối cắt câu mẫu theo số ký tự cho phép, kể cả khoảng trắng.

Phần PyTorch cần mô hình, bảng ký tự và bộ đề gốc của bài 005. Kiểm tra các câu trong [practice.json](practice.json) trước khi dùng, kể cả các câu trùng ý với đề kiểm tra. Hàm `fine_tune_copy` chỉ cập nhật bản sao. Giữ nguyên cách chấm của bài 005 khi so sánh hai bản. Thử thay đổi giới hạn token trong một thí nghiệm riêng.

---

[All chapters](../README.md) · [Next · 009 — Evaluating Language Models](../009-evaluating-language-models/README.md)
