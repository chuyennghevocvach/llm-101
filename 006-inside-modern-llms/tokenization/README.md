# 006 — Tokens and embeddings

Take the last two syllables of **Hôm qua ba mua ba con ba ba.** and type them on a line of their own. What happens to the space before the first one?

Run the commands below from this directory. Each program writes to the terminal. The two text files contain the output from the checked runs.

## 1. Compute the example on paper

[paper.py](paper.py) uses only the Python standard library. Try predicting the IDs before you run it.

```sh
python3 paper.py
```

The program counts adjacent pairs separately on three lines. In `ba ba` it counts both copies of `ba` and the two pairs that touch the space. It learns one rule, then scans a fresh `ba ba` from left to right. When a pair matches, the scan advances two characters.

Compare [the example output](paper.txt) with your numbers. The five IDs become `[3, 2, 3]`. In the last three lines, read each row as position, piece, ID and embedding. The three-number vectors are made up for the lesson.

## 2. Check the real tokenizer and model

[smollm2.py](smollm2.py) uses the **base** [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) checkpoint. Use a Python 3.12 virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch transformers==4.57.6 tokenizers==0.22.2
python smollm2.py
```

The first run needs an internet connection to fetch the pinned files, including about 269 MB of weights. Subsequent runs can reuse the Hugging Face cache. To work offline with an existing copy of that revision, pass the directory containing `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json` as the only argument.

```sh
python smollm2.py ./local-model
```

### Reading the output

- Each pair of lines begins with the quoted text and its UTF-8 bytes, then lists IDs and the tokenizer’s internal spellings. `Ġ` represents the space in `Ġba`. The program checks that decoding the entire sequence returns the original text, including the exact accent spelling.
- To find the four occurrences, the script encodes `" ba"` and finds that ID in the full sentence. Counting from zero gives positions 5, 8, 10 and 11. A leading space changes `"ba ba"` from `[8094, 25594]` to `[25594, 25594]`.
- The script makes one forward pass. In `output.hidden_states[0][0]`, the first index selects the embeddings and the second selects the only sentence. Change the first index to `-1` to get the final hidden states. Both arrays have 13 rows of 576 values.
- The script prints three values per vector and compares all 576. The input rows match. The final states for positions 5 and 8 differ. The model sees different prefixes at different positions, so this comparison cannot tell us which Vietnamese meaning it assigned to either token.

[Recorded output](smollm2.txt) comes from the local snapshot on an ARM64 CPU with Python 3.12.9, PyTorch 2.15.0, Transformers 4.57.6 and Tokenizers 0.22.2. The model ran in evaluation mode with 32-bit floating-point arithmetic. Token IDs should match exactly for this revision. The last decimal places of hidden states can vary with the implementation and hardware. No text was generated.
