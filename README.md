# LLM 101

The 12 chapters build a language model in pure Python, move to PyTorch and follow inference through a C++ engine to a Raspberry Pi. Start with Python 3.12. The first three chapters need only the standard library.

## 1. Understanding LLMs from scratch

| Chapter | Guide | Exercise |
| --- | --- | --- |
| 001 | [What Is a Large Language Model?](001-what-is-a-large-language-model/README.md) | Count continuations in four kitchen passages. |
| 002 | [MicroGPT — Inference from Scratch](002-microgpt-inference-from-scratch/README.md) | Score `emma` and generate names with the Chapter 003 checkpoint. |
| 003 | [MicroGPT — Training from Scratch](003-microgpt-training-from-scratch/README.md) | Train on Karpathy’s names.txt and generate names. |
| 004 | [Understanding Self-Attention](004-understanding-self-attention/README.md) | Compare a bigram table with two attention heads. |

Each chapter runs on its own. [Chapter 002](002-microgpt-inference-from-scratch/README.md) includes the model from [Chapter 003’s default run](003-microgpt-training-from-scratch/training.txt). First use the supplied weights, then train from scratch on [Karpathy’s names dataset](003-microgpt-training-from-scratch/names.txt) and repeat inference with the new checkpoint. Run these commands from the repository root.

```sh
python3.12 -B 002-microgpt-inference-from-scratch/inference.py
python3.12 -B 003-microgpt-training-from-scratch/train.py
python3.12 -B 002-microgpt-inference-from-scratch/inference.py 003-microgpt-training-from-scratch/model
```

Chapter 003 runs 1,000 updates by default. Add `--steps 32033` to train on every row. Both commands for training replace the three files in Chapter 003’s `model/` folder. To test both chapters without replacing local results, run the following commands.

```sh
python3.12 -B -m unittest discover -s 002-microgpt-inference-from-scratch
python3.12 -B -m unittest discover -s 003-microgpt-training-from-scratch
```

## 2. Building and understanding modern LLMs

| Chapter | Guide | Exercise |
| --- | --- | --- |
| 005 | [Building and Training a GPT with PyTorch](005-building-and-training-a-gpt-with-pytorch/README.md) | Check causal masking, train TinyGPT and keep the step 950 baseline. |
| 006 | [Inside Modern LLMs](006-inside-modern-llms/README.md) | Inspect token boundaries and estimate cache memory. |
| 007 | [From Base Model to Assistant](007-from-base-model-to-assistant/README.md) | Trace which tokens count toward the assistant loss. |
| 008 | [How Reasoning Models Work](008-how-reasoning-models-work/README.md) | Grade answers and prepare a copy of the chapter 005 model. |

## 3. Engineering LLMs

| Chapter | Guide | Exercise |
| --- | --- | --- |
| 009 | [Evaluating Language Models](009-evaluating-language-models/README.md) | Score intents, arguments and exact matches. |
| 010 | [Optimizing Inference](010-optimizing-inference/README.md) | Estimate latency and cache size. |
| 011 | [Inside a C++ Inference Engine](011-inside-a-cpp-inference-engine/README.md) | Compile a single attention head with C++17. |
| 012 | [Running an LLM on Raspberry Pi](012-running-an-llm-on-raspberry-pi/README.md) | Review the recorded timings or run the experiment with NanoInference on a Pi. |
