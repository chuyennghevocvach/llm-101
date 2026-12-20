# 006 — Inside Modern LLMs

Begin with [tokens and embeddings](tokenization/README.md) to see how the tokenizer counts positions. You can inspect the [recorded output](tokenization/smollm2.txt) offline.

## How much memory does the story need?

The calculator reproduces section 7 with integer arithmetic. It uses Python 3.12 and the standard library. It doesn’t download a model or measure memory on your machine.

From this directory, run the [calculator](cache_size.py) with the article’s defaults.

```sh
python3 cache_size.py
```

```text
Qwen2.5-7B: 234,881,024 bytes (224 MiB)
DeepSeek-V3: 287,834,112 bytes (274.5 MiB)
Extra space relative to Qwen: 22.5%
```

## Follow one token

The two widths in `cache_bytes` describe what one block keeps for a single token.

- [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json) has 28 blocks. Four key heads with 128 numbers each take 512 slots. The values take another 512. One token occupies 28 × (512 + 512) = 28,672 slots.
- [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) has 61 main blocks. In the [compressed implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py), the two widths are `kv_lora_rank` and `qk_rope_head_dim`. One token occupies 61 × (512 + 64) = 35,136 slots.

Multiply by the number of tokens and the bytes per slot. Dividing by 1,048,576 converts bytes to MiB.

## Change one assumption

```sh
python3 cache_size.py --tokens 2048
python3 cache_size.py --tokens 4096 --bytes 1
```

Both estimates halve in either case. Qwen needs 112 MiB and DeepSeek needs 137.25 MiB. The percentage stays the same because both totals scale by the same factor.

The calculator accepts one sequence of 1 to 131,072 tokens and one, two or four bytes per number. These are arithmetic scenarios. Actual runtimes can impose shorter limits, cache expanded vectors, store extra scales, pad allocations or reserve space in advance. Model weights and temporary working memory are excluded.

---

[All chapters](../README.md) · [Next · 007 — From Base Model to Assistant](../007-from-base-model-to-assistant/README.md)
