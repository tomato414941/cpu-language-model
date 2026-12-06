# Trainable built-in in-context cache versus post-hoc in-context cache

Run on 2026-12-06. Does training the model end-to-end with `--in-context-cache` (adding in-context suffix-cache residual hints and a learned output probability mixture gate inside `GPT.forward`) beat the 4-hour 200M COUNT baseline and its post-hoc `score.py --in-context-cache` overlay on the same 4-vCPU server?

## Setup

Both training arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part ten-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server. The candidate added `--in-context-cache` during `learn.py` training (`runs/ab-4h-count-ic-w384l10-v2x16k/points/00004.002h`, scored on `selection-05cd62cea5a690b1` with context length 2048).

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | 200M COUNT (4h) | + Post-hoc IC cache | + Trainable `--in-context-cache` (4h) | Trainable vs COUNT | Trainable vs Post-hoc IC |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | 1.9652 | 1.9499 | 1.9937 | +1.45% (worse) | +2.24% (worse) |
| `math_bpb` | 1.2498 | 1.2461 | 1.2857 | +2.87% (worse) | +3.18% (worse) |
| `code_bpb` | 1.5301 | 1.5307 | 1.5827 | +3.44% (worse) | +3.40% (worse) |
| `val_bpb` | 1.3078 | 1.3038 | 1.3145 | +0.51% (worse) | +0.82% (worse) |
| Training tokens (4h) | 36.01M | 36.01M | 34.18M | -5.1% | -5.1% |
| Train peak RSS (MB) | 5,704 | 5,704 | 5,766 | +62 MB | +62 MB |

## Findings

- Rejected for end-to-end training. Training with `--in-context-cache` regressed all four suites (+0.51% to +3.44% vs COUNT alone, +0.82% to +3.40% vs post-hoc `--in-context-cache`), even though training loss dropped sharply (`3.33` at step 1,800; `4.51` at step 200 vs `5.16` for COUNT alone).
- Mechanism: during 1,024-token training chunks, same-document verbatim repeats give the built-in cache an easy low-loss shortcut, offloading gradient pressure from the neural backbone (`in_context_resid_gates = [0.855, -0.563, 0.003]`, `in_context_gate.bias = -3.88`). On shorter OLMES evaluation prompts with fewer verbatim repeats, the under-trained backbone loses on QA (+1.45%), math (+2.87%), and code (+3.44%), and still loses on long-document validation (+0.51%).
- Generation check (`write.py` on `def fibonacci(n):`, temperature 0.0): built-in `GPT(in_context_cache=True)` feeds its own emitted tokens back into the cache and collapsed into a greedy digit loop (`10000000...`). By contrast, post-hoc `--in-context-cache` learns only from the prompt during `write.py`, avoids self-reinforcing loops, costs zero extra training time or RAM, and improves `qa_bpb`, `math_bpb`, and `val_bpb`.
- Bonus production verification during scoring (commit `19cc00a` with native AVX2/OpenMP kernels and mmap `CountTable`): eval wall time dropped from `867.2s` to `640.7s` (1.35x speedup), cached `write.py` rose to `55.6–58.5 tok/s`, and `write.py` peak RSS dropped from `2,041 MB` to `1,447 MB` (-594 MB).
