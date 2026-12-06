# Native AVX2/OpenMP CPU kernels and grouped HierarchicalHead

Run on 2026-12-06. Does replacing the model's hottest non-GEMM ops (`GatedState`, `DynamicTanh`, `local_mix`, `mix_previous`, `scalar_prelu`) with AVX2+FMA+OpenMP C kernels (`native/ops.c`) and grouping `HierarchicalHead`'s active tail slices into a single-pass loss (`gpt.py`, commits `99b66c6` / `19cc00a`) speed up 4-hour training and evaluation without changing the math, and how much BPB do the extra training tokens yield?

## Setup

Both training arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part ten-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server, scored on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`) with context length 2048. Numerically, native vs PyTorch 1-step training loss diff on `w384-l10` is `0.00e+00`, max parameter gradient diff is `4.60e-09`, and eval logprob max diff is `1.91e-06`.

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | PyTorch 200M COUNT (4h) | Native 200M COUNT (4h) | Delta (Native vs PyTorch) | Native + Post-hoc IC |
|---|---:|---:|---:|---:|
| `qa_bpb` | 1.9652 | 1.9692 | +0.20% (flat/noise) | 1.9534 (-0.80% vs native) |
| `math_bpb` | 1.2498 | 1.2237 | -2.09% (better) | 1.2224 |
| `code_bpb` | 1.5301 | 1.4929 | -2.43% (better) | 1.4944 |
| `val_bpb` | 1.3078 | 1.2917 | -1.23% (better) | 1.2884 |
| Training tokens (4h) | 36.01M (step 2,198) | 42.35M (step 2,585) | +17.6% | — |
| Eval wall time (s) | 867.2 | 653.1 | -24.7% (1.33x faster) | 649.8 |
| Train peak RSS (MB) | 5,704 | 5,147 | -557 MB | — |
| Write peak RSS (MB) | 2,041 | 1,447 | -594 MB (with mmap) | — |
| Cached `write.py` (tok/s) | 50.97 | 56.60 | +11.0% | — |

## Findings

- Adopted as the new 4-hour baseline. With zero mathematical change, the native CPU kernels delivered +17.6% more real end-to-end training tokens in 4 hours (42.35M vs 36.01M), cut training peak RSS by 557 MB (5,147 MB vs 5,704 MB), sped up evaluation by 1.33x (653.1s vs 867.2s), and improved `math_bpb` (-2.09%), `code_bpb` (-2.43%), and `val_bpb` (-1.23%), while `qa_bpb` stayed within the ~0.2% single-run variance (+0.20%).
- Stacking writing-safe post-hoc `--in-context-cache` (`score.py --in-context-cache`) on the native baseline again improved `qa_bpb` (1.9692 -> 1.9534, -0.80%), `math_bpb` (1.2237 -> 1.2224), and `val_bpb` (1.2917 -> 1.2884) at 0 extra training time or RAM.
- Next controlled paired A/B on this exact Track A binary: adding `--count-output` (output-side COUNT probability mixture) with all other flags identical.
