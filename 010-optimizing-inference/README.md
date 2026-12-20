# 010 — Optimizing Inference

## Estimate the wait for Leo’s story

[Python calculator](estimate.py)

Use Python 3.12 from this folder. The calculator needs only the standard library. It loads no model and makes no network requests.

```sh
python3 estimate.py
```

## Try one change at a time

Edit the constants at the top of the file, then run the command again. These are **calculated expectations**, using the same first-token time throughout. Each row starts from the defaults.

| Change | Estimated time | Allocated KV cache |
|---|---:|---:|
| Defaults, 32 output tokens | 462.9 ms | 22.5 MiB |
| `OUTPUT_TOKENS = 1` | 287.7 ms | 22.5 MiB |
| `SPEED_FACTOR = 2.0` | 375.3 ms | 22.5 MiB |
| `RESERVED_POSITIONS = 1024` | 462.9 ms | 45.0 MiB |

Now set both `OUTPUT_TOKENS = 1` and `SPEED_FACTOR = 2.0`. With zero decode steps, the first-token wait is all that remains.

The Q8_0 inputs are NanoInference’s Apple M4 medians for four threads, 57 prompt tokens, 512 positions and 32 generated tokens. Only the **decode rate** changes with `SPEED_FACTOR`. The calculation assumes a complete response with no stop marker, ignores first-token printing time and holds the rate constant. Real timing can change with prompt length, output length, cache capacity and hardware.

The 9-head figure is a hypothetical comparison with the same layer count, head width and FP32 precision. Both cache estimates exclude weights and other memory. The two proposed prompt and capacity tests in the lesson require a real inference engine.

## Thử lại phép tính

Trong file `estimate.py`, đổi từng thông số rồi chạy lại lệnh trên. Bảng ghi kết quả **tính trước**. Mỗi dòng chỉ đổi một thông số so với ban đầu.

- `OUTPUT_TOKENS` là số token muốn viết. Thử cho bằng 1.
- `SPEED_FACTOR` là hệ số nhân tốc độ decode. Giữ một token đầu ra rồi tăng hệ số lên 2. Thời gian chờ vẫn vậy vì chưa cần bước decode nào.
- `RESERVED_POSITIONS` là số vị trí dành sẵn. Tăng từ 512 lên 1.024 thì dung lượng KV cache tăng gấp đôi.

Chương trình giữ nguyên thời gian chờ token đầu tiên. Muốn biết thay đổi prompt hay dung lượng cache ảnh hưởng ra sao tới thời gian thực tế, mình cần đo trên máy chạy mô hình. Con số cho chín KV head chỉ dùng để so sánh.

---

[All chapters](../README.md) · [Next · 011 — Inside a C++ Inference Engine](../011-inside-a-cpp-inference-engine/README.md)
