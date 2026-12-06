# Dynamic early exit and weight-shared deep loops

Run on 2026-12-05. Does routing half the tokens out after layer 6 (`--exit-layer 6 --exit-share 0.5`) and looping layers 6..9 twice for the remaining tokens (`--deep-loops 2`) beat the 4-hour 200M COUNT baseline on the same 4-vCPU server?

## Setup

Both runs used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part nine-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server, scored on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`) with context length 2048. The candidate added `--exit-layer 6 --exit-share 0.5 --deep-loops 2` (commit `9a33a9d`).

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | 200M COUNT baseline (4h) | + `loop6x2` (4h) | Change |
|---|---:|---:|---:|
| `qa_bpb` | 1.9652 | 2.0195 | +2.76% (worse) |
| `math_bpb` | 1.2498 | 1.2935 | +3.50% (worse) |
| `code_bpb` | 1.5301 | 1.6216 | +5.98% (worse) |
| `val_bpb` | 1.3078 | 1.3343 | +2.02% (worse) |
| Training tokens (4h) | 36.01M | 32.82M | -8.9% |
| Eval time (s) | 867.2 | 701.9 | -19.1% |
| Train peak RSS (MB) | 5,704 | 5,941 | +237 MB |
| Cached `write.py` (tok/s) | 50.97 | 51.93 | +1.9% |

## Findings

- Rejected. Adding `--exit-layer 6 --exit-share 0.5 --deep-loops 2` regressed all four suites by +2.02% to +5.98%, erasing nearly all of the COUNT gain on `code_bpb` (1.6216 vs 1.6309 without COUNT) and falling behind the no-COUNT baseline on `math_bpb` (1.2935 vs 1.2777).
- Although eval time dropped 19.1% (701.9s vs 867.2s), training throughput fell 8.9% (32.82M vs 36.01M tokens in 4 hours; 2,098 to 2,470 tok/s) because looping layers 6..9 twice in backward plus dynamic gather/scatter cost more than the skipped tokens saved on 4 vCPUs.
- Quantile-calibrated `exit_bias` drifted to +48.312 (`deep_share` stayed 0.43 to 0.53 during training) and the final COUNT residual gate flipped negative (`count_gates = [1.0416, 0.5849, -0.0718]` vs `[0.947, 0.447, 0.155]` in baseline). Compacting only the routed tokens into contiguous positions 0, 1, ... alters the effective positional spacing seen by deep attention windows, RoPE, `attention_local`, `mlp_shift`, and `GatedMemory`, while exiting tokens skip layers 6..9 entirely.
