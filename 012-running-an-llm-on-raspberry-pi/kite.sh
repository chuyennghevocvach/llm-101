#!/bin/sh
# Run from the NanoInference project root. Each run gets a fresh directory.
set -eu
export LC_ALL=C
model=models/SmolLM2-135M-Instruct-Q4_K_M.gguf
prompt='The red kite was stuck in a tree.'
system='Continue the story in simple English. Write only the story.'
out=$(mktemp -d ./kite-results.XXXXXX)
echo "Results: $out"

# A stop marker alone writes a newline. Check the token count too.
for t in 1 2 4; do
    ./build/nano-inference "$model" --ctx-size 512 --threads "$t" \
        --system "$system" -i "$prompt" -n 64 -t 0 \
        > "$out/$t.txt" 2> "$out/$t.metrics" || {
        cat "$out/$t.metrics" >&2
        exit 1
    }
    grep -Eq '^generated_tokens=[1-9][0-9]*$' "$out/$t.metrics" || {
        echo "No text tokens with $t threads. Check $out/$t.metrics." >&2
        exit 1
    }
    if [ "$t" != 1 ]; then
        cmp "$out/1.txt" "$out/$t.txt"
    fi
done
echo "All three stories match."

# The benchmark starts a fresh process per trial at temperature zero.
# For example, 2.log holds five measured two-thread runs and their medians.
unset NANO_LLM_BIN REFERENCE_BIN
for t in 1 2 4; do
    echo "Measuring $t threads..."
    MODEL="$model" CTX_SIZE=512 THREADS="$t" \
        PROMPT="$prompt" SYSTEM="$system" NEW_TOKENS=64 \
        sh scripts/benchmark.sh > "$out/$t.log"
    grep -E '^(generated_tokens=|stop=|median_)' "$out/$t.log"
done
