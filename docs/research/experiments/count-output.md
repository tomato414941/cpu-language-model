# Output-side COUNT probability mixture (`--count-output`)

Run on 2026-12-06. Does adding an exact convex output probability mixture from the 200M COUNT table (`--count-output`) trained end-to-end through the mixture loss improve on the 4-hour Track A native 200M COUNT baseline on the same 4-vCPU server?

## Setup

Both arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part ten-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server and native binary (commit `19cc00a`). The candidate added `--count-output` (`runs/ab-4h-count-out-native-w384l10-v2x16k/points/00004.001h`, scored on `selection-05cd62cea5a690b1` with context length 2048).

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | Native 200M COUNT (4h) | + `--count-output` (4h) | Delta | Native + Post-hoc IC | `--count-output` + Post-hoc IC |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | 1.9692 | **1.9504** | **-0.95% (better)** | 1.9534 | **1.9341 (-0.99%)** |
| `math_bpb` | **1.2237** | 1.2441 | +1.67% (worse) | **1.2224** | 1.2410 (+1.52%) |
| `code_bpb` | **1.4929** | 1.4937 | +0.05% (flat) | 1.4944 | 1.4940 (-0.03%) |
| `val_bpb` | **1.2917** | 1.2992 | +0.58% (worse) | **1.2884** | 1.2956 (+0.56%) |
| Training tokens (4h) | 42.35M | 41.48M | -2.05% | — | — |
| Eval wall time (s) | 653.1 | 674.0 | +3.2% | 649.8 | 706.3 |
| Train peak RSS (MB) | 5,147 | 5,094 | -53 MB | — | — |

## Findings

- Rejected in end-to-end mixture-loss form. Adding `--count-output` strongly improved `qa_bpb` (-0.95%, and -0.99% stacked with post-hoc `--in-context-cache`, reaching `1.9341`) at virtually zero training speed (-2.05% tokens) or RAM (-53 MB) cost, but regressed `math_bpb` (+1.67%) and `val_bpb` (+0.58%) with `code_bpb` flat (+0.05%).
- Mechanism (matches the trainable `--in-context-cache` finding in [in-context-cache.md](in-context-cache.md)): optimizing the neural backbone directly through the convex mixture loss `-(log((1 - λ) p_neural + λ p_count))` scales the backbone gradient by `(1 - λ) p_neural / p_mix`. Wherever corpus n-grams predict frequent lexical tokens, `p_count` absorbs loss and starves the neural backbone of gradients (`count_gates` collapsed from `[0.947, 0.447, 0.155]` to `[0.863, -0.026, 0.002]` while `count_out_gate.bias[0]` grew to `+3.91`), helping factual QA recall while weakening compositional math reasoning.
- Root-cause follow-up: detach neural log-probabilities inside the output mixture loss during training (`own_loss + mix_loss(own_logprobs.detach(), count_probs)`, mirroring `learn.py:batch_losses`) so the neural backbone receives 100% unstarved gradients while `count_out_gate` learns a pure non-negative convex overlay.
