# 012 — Running an LLM on Raspberry Pi

## A. Prepare the Raspberry Pi

These steps assume you have the NanoInference C++ source tree, including its scripts and tests. The lesson supplies [kite.sh](kite.sh) and [the earlier Pi measurements](zero-2-w.tsv). It does not distribute the engine or weights. The table is a transcription of one earlier result, with decimal points and times in milliseconds. You can check section 6 without any hardware.

### A.1 Host computer

Use Raspberry Pi Imager to install Raspberry Pi OS Lite 64-bit. Configure Wi-Fi, a username and SSH. Boot the Pi. On your host, open a terminal in the NanoInference source directory containing `CMakeLists.txt`. Use your own account and a fresh destination on a board you control.

```sh
pi=user@raspberrypi.local
git rev-parse HEAD
git status --short .
tar -cf - CMakeLists.txt include src scripts tests LICENSE |
  ssh "$pi" 'mkdir nano-kite && tar -xf - -C nano-kite'
ssh "$pi"
```

Record the source revision and any local changes. For a source copy without Git, skip both Git commands and record the release. The transfer includes the source files on disk. It leaves the host build and downloaded models behind.

### A.2 Pi terminal

Run each step in order and stop if it fails. Save the system and compiler versions with your results.

```sh
cd ~/nano-kite
sudo apt update
sudo apt install build-essential cmake curl procps
uname -m
cat /etc/os-release
cmake --version
c++ --version
```

Look for `aarch64` and CMake 3.20 or later. Build with one job to conserve memory. NEON enables Arm instructions that work on several numbers at once.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNANOLLM_NEON=ON
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
cmake --build build --target download-smollm2-Q4_K_M
model=models/SmolLM2-135M-Instruct-Q4_K_M.gguf
./build/nano-inference "$model" --ctx-size 512 --info
```

## B. Check and measure

The downloader checks the file’s SHA-256 fingerprint. Confirm `model_quantization=Q4_K_M`, `runtime_context=512` and `packed_kernel=aarch64-neon`. The default tests check components. The optional integration suite needs both Q4_K_M and Q8_0. Run sections 4 and 5 in the same Pi terminal.

### B.1 Watch the board

Open two more SSH sessions on the Pi. Run one command in each. Record the power supply, cooling, temperature, clock and flags before, during and after the trials.

```sh
watch -n 2 'vcgencmd measure_temp
vcgencmd measure_clock arm
vcgencmd get_throttled'
```

```sh
vmstat 1
```

The `0x4` bit means throttling now. The `0x40000` bit records earlier throttling. Skip the first line of data from `vmstat`. Sustained nonzero `si` or `so` indicates swap traffic. Stop both monitors with Ctrl+C after the trials.

### B.2 Check the output, then measure

On the host, from this guide’s directory, send the script to the same Pi. Substitute your account again if you opened a new terminal.

```sh
scp kite.sh user@raspberrypi.local:~/nano-kite/
```

Back in the original Pi terminal, run the following command.

```sh
sh kite.sh
```

Each run creates a fresh `kite-results.*` folder. Compare the check stories in `1.txt`, `2.txt` and `4.txt`. The script stops on a difference or zero generated tokens. Read the matching story for relevance.

For each thread count, the benchmark script does one warm-up and five measured starts. It retains measurements, not the text of those timed runs. Check the five sets of `prompt_tokens`, `generated_tokens`, `decode_steps` and `stop` in each log before comparing medians. Keep the logs and board observations together. If you see a slowdown, repeat with the second loop in `kite.sh` ordered `4 2 1`.

---

[All chapters](../README.md) · [Tiếng Việt](README_VI.md)
