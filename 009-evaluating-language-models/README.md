# 009 — Evaluating Language Models

## Grade two home assistant replies

What happens to the three scores if you correct only the device name? Try predicting the counts before you edit anything.

The [two replies](replies.json) are invented for this exercise. The [grader](evaluate.py) works offline with the Python 3.12 standard library. It reads the file beside the script and prints a scorecard. It never sends commands, calls a model or changes your files.

From this folder, run

```sh
python3 evaluate.py
```

## Read the answer key

The two entries in `ANSWER_KEY` are fixed. Edit only `replies.json`.

| Request | Intent | Arguments |
|---|---|---|
| Turn off the kitchen light in five minutes. | `schedule_device_action` | `kitchen_light`, `off`, 300 seconds |
| Turn off the bedroom fan. | `turn_off_device` | `bedroom_fan` |

The validator knows three devices, two immediate switch operations and one scheduled operation. It checks the required fields and accepts whole-second delays from 1 through 86,400. The grader then compares the intent and all arguments independently. An exact match requires both on the **same row**.

## Predict the changes

Expected output with the supplied file

```text
light: intent=True, arguments=False
fan: intent=False, arguments=True
Intent: 1/2
Arguments: 1/2
Exact: 0/2
```

Apply the edits in order. Run the script after each one.

| Edit | Intent | Arguments | Exact |
|---|---:|---:|---:|
| Replace `garage_light` with `kitchen_light`. | 1/2 | 2/2 | 1/2 |
| Replace `turn_on_device` with `turn_off_device`. | 2/2 | 2/2 | 2/2 |
| Change 300 to 0. The scheduled reply fails validation. | 1/2 | 1/2 | 1/2 |

A missing reply earns zero. The denominator stays at two because the grader loops over the answer key. Start with valid JSON and use each field name once. The exercise assumes a well-formed file.

## Where the 30-request scores came from

The larger table in section 3 is a separate, recorded text evaluation of SmolLM2-135M-Instruct Q8_0. Its 16 supported requests, 4 requests needing clarification and 10 unsupported requests produced 7, 0 and 10 correct intents respectively. Exact matches were 5, 0 and 10. All 30 replies passed validation. Only the 16 supported requests counted toward argument accuracy, which was 5/16.

These figures describe that development set. Running the two-row exercise won’t reproduce the model evaluation.

---

[All chapters](../README.md) · [Next · 010 — Optimizing Inference](../010-optimizing-inference/README.md)
