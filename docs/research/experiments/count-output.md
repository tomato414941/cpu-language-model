# Output-side COUNT probability mixture (`--count-output`)

Run on 2026-12-06. Does adding an exact convex output probability mixture from the 200M COUNT table (`--count-output`) improve on the 4-hour Track A native 200M COUNT baseline on the same 4-vCPU server, and does decoupling `count_out_gate` from neural backbone gradients (`_CombineGrads`, commits `a6360e7` / `50ed1ae`) eliminate the gradient starvation observed in end-to-end mixture-loss training?

## Setup

All three arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part ten-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server with native AVX2/OpenMP kernels, scored on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`) with context length 2048:

1. **Native 200M COUNT baseline** (commit `19cc00a`): `runs/ab-4h-count-native-w384l10-v2x16k/points/00004.000h`.
2. **End-to-end `--count-output`** (commit `19cc00a`): `runs/ab-4h-count-out-native-w384l10-v2x16k/points/00004.001h` (backpropagates mixture loss directly into the neural backbone).
3. **Decoupled `--count-output`** (commit `353c6de`, `_CombineGrads`): `runs/ab-4h-count-out-decoupled-w384l10-v2x16k/points/00004.001h` (backbone learns from pure neural NLL while `count_out_gate` learns the convex mixture over detached neural log-probabilities and detached `x_head`, keeping exact mixture NLL forward values).

## Results

The measure is bits per UTF-8 byte (lower is better).

### Plain (`score.py`)

| Metric | Native 200M COUNT (4h) | End-to-end `--count-output` | **Decoupled `--count-output`** | Decoupled vs Baseline | Decoupled vs End-to-end |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | 1.9692 | 1.9504 (-0.95%) | **1.9384** | **-1.56% (better)** | **-0.62% (better)** |
| `math_bpb` | 1.2237 | 1.2441 (+1.67%) | **1.2231** | **-0.05% (better)** | **-1.69% (better)** |
| `code_bpb` | **1.4929** | 1.4937 (+0.05%) | 1.4985 | +0.38% | +0.32% |
| `val_bpb` | 1.2917 | 1.2992 (+0.58%) | **1.2866** | **-0.39% (better)** | **-0.97% (better)** |
| Training tokens (4h) | 42.35M | 41.48M (-2.05%) | 41.76M | -1.39% | +0.68% |
| Eval wall time (s) | 653.1 | 674.0 (+3.2%) | 662.4 | +1.4% | -1.7% |
| Train peak RSS (MB) | 5,147 | 5,094 (-53 MB) | **5,072** | **-75 MB** | -22 MB |
| `count_gates` | `[0.947, 0.447, 0.155]` | `[0.863, -0.026, 0.002]` | **`[0.939, 0.365, 0.147]`** | Preserved | Collapse eliminated |

### Stacked with post-hoc `--in-context-cache` (`score.py --in-context-cache`)

| Metric | Native + Post-hoc IC | End-to-end + Post-hoc IC | **Decoupled + Post-hoc IC** | Decoupled + IC vs Baseline + IC | Cumulative vs Pre-COUNT 4h (`2.0443 / 1.2777 / 1.6309 / 1.3521`) |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | 1.9534 | 1.9341 (-0.99%) | **1.9247** | **-1.47% (better)** | **-5.85%** |
| `math_bpb` | 1.2224 | 1.2410 (+1.52%) | **1.2211** | **-0.11% (better)** | **-4.43%** |
| `code_bpb` | **1.4944** | 1.4940 (-0.03%) | 1.4998 | +0.36% | **-8.04%** |
| `val_bpb` | 1.2884 | 1.2956 (+0.56%) | **1.2833** | **-0.40% (better)** | **-5.09%** |
| Eval wall time (s) | 649.8 | 706.3 | 678.8 | +4.5% | — |
| Write peak RSS (MB) | 1,447 | — | 1,447 | 0 MB | — |

### Canonical `knowledge-en-part-2` (`mixing.py`, OLMES 5 categories + Paloma 21 domains)

Scored via `mixing.py record` + `mixing.py models --plain` on the full `selection-05cd62cea5a690b1` + `paloma-val-sample-0ee493497ff12446` (`evaluation.improvement` weights the five OLMES categories at 1 each and byte-weighted Paloma `text` at 5):

| Model (4h) | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs Pre-COUNT `base` | KE2 vs `count_native` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-COUNT `base` (alone) | 2.2108 | 2.0074 | 1.6819 | 1.2777 | 1.6309 | 1.5030 | +0.00% | — |
| `count_native` (alone) | 2.1582 | 1.9101 | 1.6164 | 1.2237 | **1.4929** | 1.4517 | +4.08% | +0.00% |
| **Decoupled `--count-output` (alone)** | **2.1037** | **1.8865** | **1.6123** | **1.2231** | 1.4985 | **1.4478** | **+4.57%** | **+0.50%** |
| Pre-COUNT `base` (+ continuous caches) | 2.1847 | 1.9812 | 1.6206 | 1.2670 | 1.5935 | 1.4819 | +0.00% | — |
| `count_native` (+ continuous caches) | 2.1319 | 1.8884 | 1.5788 | **1.2143** | 1.4680 | 1.4352 | +3.75% | +0.00% |
| **Decoupled `--count-output` (+ continuous caches)** | **2.0808** | **1.8654** | **1.5707** | 1.2144 | **1.4672** | **1.4306** | **+4.31%** | **+0.58%** |

## Findings

- **End-to-end mixture loss rejected**: optimizing the neural backbone directly through `-(log((1 - λ) p_neural + λ p_count))` scales the backbone gradient by `(1 - λ) p_neural / p_mix`. Wherever corpus n-grams predict frequent lexical tokens, `p_count` absorbs loss and starves the neural backbone (`count_gates` collapsed from `[0.947, 0.447, 0.155]` to `[0.863, -0.026, 0.002]`), improving `qa_bpb` (-0.95%) at the cost of `math_bpb` (+1.67%) and `val_bpb` (+0.58%).
- **Decoupled `--count-output` adopted as the new 4-hour baseline**: routing pure neural NLL gradients to the backbone and mixture-loss gradients exclusively to `count_out_gate` via `_CombineGrads` completely eliminated the residual-gate collapse (`count_gates = [0.9388, 0.3651, 0.1468]`) and let `count_out_gate` learn selective lexical backoff (feature-column mean abs weight `0.2782` vs hidden-column `0.0342`, `bias = [3.7675, -0.3833, -0.1013, 0.2652, 0.198, 0.1108, 0.0475]`).
- Because the neural backbone stayed unstarved, decoupled `--count-output` not only erased the `math_bpb` (`1.2441 -> 1.2231`, -1.69%) and `val_bpb` (`1.2992 -> 1.2866`, -0.97%) regressions — beating the Track A baseline on both — it also outperformed the end-to-end version on `qa_bpb` itself (`1.9504 -> 1.9384`, **-1.56%** vs baseline; **1.9247** with post-hoc `--in-context-cache`), at lower training peak RSS (`5,072 MB`, -75 MB), matching write peak RSS (`1,447 MB`, `40.0–54.0 tok/s`), and coherent temperature `0.8` generation.
- Next controlled paired A/B on this new decoupled `--count-output` baseline: adding sparse block-hashed FFN capacity (`--mlp-blocks 8 --mlp-active 1`).
