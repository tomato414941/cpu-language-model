# Sparse block-hashed FFN (`HashedMLP`, `--mlp-blocks 8`)

Run on 2026-12-06/07. Does replacing the ten dense SwiGLU MLPs (`2.21M` parameters) with 8-block token-hashed sparse MLPs (`--mlp-blocks 8 --mlp-active 1`, `17.69M` MLP parameters, constant per-token FLOPs `5.212e+07`) trained via `block_adamw` improve on the 4-hour decoupled `--count-output` baseline on the same 4-vCPU server?

## Setup

Both arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), decoupled `--count-output` (`_CombineGrads`), the same 24-part ten-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server with native AVX2/OpenMP kernels, scored on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`) with context length 2048:

- **Baseline (dense MLP)**: `runs/ab-4h-count-out-decoupled-w384l10-v2x16k/points/00004.001h` (`49.58M` dense parameters, MLPs updated by Muon).
- **Candidate (`--mlp-blocks 8 --mlp-active 1`)**: `runs/ab-4h-count-out-decoupled-mlp8-w384l10-v2x16k/points/00004.001h` (`65.07M` dense parameters, MLPs updated by `block_adamw`, commit `5634fdc`).

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | Dense Decoupled `--count-output` (4h) | + `--mlp-blocks 8` (4h) | Delta |
|---|---:|---:|---:|
| `qa_bpb` | **1.9384** | 1.9693 | +1.60% (worse) |
| `math_bpb` | **1.2231** | 1.2739 | +4.15% (worse) |
| `code_bpb` | **1.4985** | 1.5483 | +3.32% (worse) |
| `val_bpb` | **1.2866** | 1.3120 | +1.97% (worse) |
| Training tokens (4h) | 41.76M (step 2,549) | 37.62M (step 2,296) | -9.93% |
| Eval wall time (s) | 662.4 | 770.3 | +16.3% slower |
| Train peak RSS (MB) | 5,072 | 5,480 | +408 MB |
| Cached `write.py` (tok/s) | 40.0–54.0 | 38.4–41.1 | slower |
| Write peak RSS (MB) | 1,447 | 1,565 | +118 MB |

## Findings

- **Rejected decisively at 4-hour scale.** Adding `--mlp-blocks 8 --mlp-active 1` regressed every suite by `+1.60%` to `+4.15%`, cut 4-hour training tokens by `-9.93%`, slowed evaluation by `+16.3%`, slowed cached generation (`38.4–41.1` vs `40.0–54.0 tok/s`), collapsed `def fibonacci(n):` into a digit loop (`300,000,000...`) even at `temperature=0.8`, and increased both train (`+408 MB`) and write (`+118 MB`) peak RSS.
- All 8 blocks per layer trained evenly (`c_proj` block norms `2.73–2.85` at layer 0, `3.06–3.13` at layer 5, `2.92–3.06` at layer 9), ruling out routing collapse or dead blocks.
- Mechanism: the regression is far larger than the `-9.93%` token shortfall alone accounts for (especially `math_bpb` `+4.15%` and `code_bpb` `+3.32%`). Three factors compound at 4-hour CPU scale: (1) each MLP block receives only `1/8` of the token updates (`4.7M` tokens per block), starving compositional math/code weights shared across token types; (2) `HashedMLP` replaces Muon with `block_adamw` on all 10 MLP layers; (3) splitting batch GEMMs into 8 scattered per-block matmuls with `argsort`/`index_select`/`index_add` adds ~10% training and ~16% eval CPU overhead.
- Dense decoupled `--count-output` (`qa 1.9384 / math 1.2231 / code 1.4985 / val 1.2866`, canonical `knowledge-en-part-2` `+4.57%` over pre-COUNT baseline) remains our adopted baseline, moving next to 16-hour scaling verification (`--eval-at 4 8 16`).
