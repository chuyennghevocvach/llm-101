# 005 — Check the causal mask

Can the model score the word after *Tom brought a* without reading *ladder* or *kite*? The two checks use the same randomly initialized model. No dataset, pretrained weights or training loop is required.

## Run the checks

Use Python 3.12 and a compatible PyTorch 2.x release. If you need PyTorch, select the command for your system in the [PyTorch installation guide](https://pytorch.org/get-started/locally/). A CPU is sufficient.

Keep [tiny_gpt.py](tiny_gpt.py) and [check_gpt.py](check_gpt.py) together. From this directory, run the following command.

```sh
python3 check_gpt.py
```

The expected shape is `[2, 5, 6]`. The model has 104,960 trainable parameters for this six-token vocabulary. A successful check prints two confirmations. An assertion failure stops the script.

The parameter count follows from the architecture. With six tokens and 64 positions, the embedding tables contain `(6 + 64) × 64 = 4,480` entries. Each block has 16,640 attention parameters, 33,088 feed-forward parameters and 256 normalization parameters. The final normalization adds 128 and the output layer adds 384. In total, `4,480 + 2 × 49,984 + 128 + 384 = 104,960`.

## Read one row

Each token ID selects a row in the embedding table and a column in the output.

| ID | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| English | . | Tom | brought | a | ladder | kite |
| Tiếng Việt | . | Nam | mang | theo | thang | diều |

The two word lists are alternative labels for the same classroom exercise. The model receives only integers. It has no translation capability.

`logits[0, 2, 4]` is the first sentence’s score for *ladder* after *Tom brought a*. Compare it with `logits[1, 2, 4]`. Both positions have seen the same three tokens. The first check compares six scores at each of three shared positions. The second checks those same scores after the ending is removed entirely. Small rounding differences are allowed.

To try a deliberate failure, change `is_causal=True` to `False` in a separate copy of the two files and rerun the check. Future positions can now affect earlier predictions. Expect a mismatch. Passing the original checks covers only these inputs. A model that ignores context altogether could pass both.