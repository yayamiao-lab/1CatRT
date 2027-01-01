# Agnes 3.1 Flash · 混合立方体 NVLink

This experiment targets [b4283781a6c11da6f795e63c734fe75741a33426](https://github.com/1CatAI/1CatRT/tree/b4283781a6c11da6f795e63c734fe75741a33426) in a separate worktree. It changes the model contract. Keep the normal Qwen4 build and its caches separate. Follow the license and build requirements of that checkout. Use Linux, SM70, CUDA 12.9 and GCC 13. The weights remain subject to their original terms.

The [converter and measurement tables](https://github.com/yayamiao-lab/V100-Inference-Lab/tree/main/agnes) describe the BF16 snapshot and the mixed NVFP4 layout. The 48 logical layers retain separate state. When sharing is enabled, the loader checks the repeated routed experts before reusing storage. Savings are about 1,728 MiB/rank for TP2 and 864 MiB/rank for TP4. Keep the original layers on disk.

Run the following from the root of the experiment branch. A full clone is recommended. Fetch the measured commit first if needed.

```bash
patchfile="$PWD/experiments/agnes/agnes.patch"
git fetch --no-tags https://github.com/1CatAI/1CatRT.git b4283781a6c11da6f795e63c734fe75741a33426
git worktree add --detach "../agnes-cat" b4283781a6c11da6f795e63c734fe75741a33426
cd "../agnes-cat"
git apply --check "$patchfile"
git apply "$patchfile"
```

Build the SM70 backend and onecat CLI as in the pinned tree. Set ONECAT_BACKEND_LIB to the matching shared library. Pack each TP size separately. Use a fresh directory for each pack. For --model at serve time, copy the config, tokenizer resources, tokenizer-compat directory and templates from the quantized checkpoint to FRONT. Exclude tensor shards, their index, partial files and conversion receipts.

```bash
onecat pack --model "$NV" --tp 2 --out "$PACK2"
ONECAT_AGNES_SHARE=1 ONECAT_BENCH_NO_PREFIX=1 onecat serve --model "$FRONT" --pack-dir "$PACK2" --tp 2 --devices 0,1 --served-name agnes --host 127.0.0.1 --port 8080 --kv-codec int8 --hicache-gb 0 --mtp-steps 3 --no-spec-dynamic --force-include-usage --gpu-memory-util 0.90 --max-context 1048576 --max-concurrency 1 --prefill-chunk 2048 --default-max-tokens 131072 --request-timeout-s 14400
```

For TP4, pack with --tp 4, use the new pack, --tp 4 --devices 0,1,2,3 and --gpu-memory-util 0.65. With a 700 MHz cap and 32K capacity, 12 fixed short requests measured 144.24 tok/s on TP2 and 204.62 on TP4.

Send text requests with reasoning_effort set to xhigh and thinking_budget set to 65536. The output limit includes thinking. To reserve all 131072 generated tokens, the rendered input must fit in 917504 tokens. Very long generations can repeat. The short-request rates above used thinking off and greedy decoding. The commands are portable examples from the measured setup. The original deployment used isolated builds and staged relinking. This consolidated patch has been checked against the pinned source. A fresh end-to-end rebuild of these examples has not been timed.
