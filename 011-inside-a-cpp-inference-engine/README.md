# 011 — Inside a C++ Inference Engine

## One attention head in C++17

What changes if a period follows a robot? [attention.cpp](attention.cpp) calculates the answer twice, first with the robot’s key and value saved, then with a fresh cache.

The example uses two positions, two numbers per vector and no external libraries. The inputs are invented. The program starts after the model has produced a query, key and value and applied the position rotations. It returns the output of a single attention head. It does not load a checkpoint or generate text.

## Build and run

From this directory on macOS or Linux, use a C++17 compiler.

```sh
c++ -std=c++17 -Wall -Wextra -Wpedantic attention.cpp -o attention
./attention
```

## Expected output

```text
Robot = [4, 0]
Period with robot = [2, 4]
Period alone = [0, 8]
Unequal scores = [3, 2]
Full cache rejected a third position
```

A successful check returns exit status zero. An unexpected result raises an exception.

## Follow the two calls

The arguments of `step` are query, key and value. Each call appends the new key and value before comparing the query with all occupied rows.

| Input | Query | Key | Value |
|---|---|---|---|
| Robot | `[1, 0]` | `[1, 0]` | `[4, 0]` |
| Period | `[1, 1]` | `[0, 1]` | `[0, 8]` |

The robot is alone in row 0, so it gets the entire weight. The period’s query produces equal scores for both keys. Softmax gives each row half the weight. A fresh head has no robot row, so the period takes its own value unchanged.

## Why check unequal scores?

A plain average passes the first three checks. The fourth uses a separate head and changes only the second query. Its first number is the square root of two times the natural logarithm of three. After dividing the dot products by the square root of two, the scores are `log(3)` and zero.

Subtracting the largest score gives zero and `-log(3)`. The exponentials are 1 and 1/3, giving weights of 3/4 and 1/4. The output is `[3, 2]`. The comparison allows a rounding error smaller than a billionth per component.

Finally, the original head is full. A third call must fail before writing past the end of the arrays.

## Try a change

In the first two calls, replace the robot’s value `{4, 0}` with `{10, 0}`. Predict which outputs change before updating the corresponding expectations. The fresh head should be unaffected.

For the underlying calculation, see section 3.2.1 of [Attention Is All You Need](https://arxiv.org/pdf/1706.03762#page=4).

---

[All chapters](../README.md) · [Next · 012 — Running an LLM on Raspberry Pi](../012-running-an-llm-on-raspberry-pi/README.md)
