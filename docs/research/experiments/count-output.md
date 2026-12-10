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

## 16-hour paired scaling verification

Run on 2026-12-07/08 (commit `5f20a9f`) to test whether the 4-hour decoupled `--count-output` advantage survives 4x longer training (~160M tokens) on the same 4-vCPU server with native AVX2/OpenMP kernels:

1. **16h no-COUNT baseline**: `runs/scale-16h-base-native-w384l10-v2x16k/points/00016.001h` (`--rate 0.25 --decay-over 16 --until 16 --eval-at 4 8 16 --average 0.998`, `step 9,788`, `160.37M` tokens, train peak RSS `4,364 MB`).
2. **16h 200M COUNT + decoupled `--count-output`**: `runs/scale-16h-count-out-decoupled-w384l10-v2x16k/points/00016.001h` (identical flags plus `--count-table runs/count-v2x16k-200m --count-output`, `step 9,681`, `158.61M` tokens, `-1.09%` tokens vs baseline, train peak RSS `5,132 MB`).

Both 16-hour points were evaluated on the same 4-thread CPU host (`OMP_NUM_THREADS=4`, context length 2048) across `score.py` (plain and post-hoc `--in-context-cache`), `mixing.py` canonical `knowledge-en-part-2`, `generation_check.py` (`T=1.0`, 20 Paloma prefixes, 256 tokens), and `write.py` (`T=0.8`, 160 tokens).

### Plain (`score.py`) and post-hoc `--in-context-cache` at 16h

| Metric | 16h no-COUNT `base` | **16h decoupled `--count-output`** | Delta (`count_out` vs `base`) | 16h `base` + post-hoc IC | 16h `count_out` + post-hoc IC |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | 1.8665 | **1.8112** | **-2.96% (better)** | 1.8567 (-0.52%) | **1.8040** (-0.40%) |
| `math_bpb` | 1.1233 | **1.0995** | **-2.12% (better)** | 1.1248 (+0.14%) | 1.1029 (+0.31%) |
| `code_bpb` | 1.3231 | **1.2689** | **-4.10% (better)** | 1.3263 (+0.24%) | 1.2729 (+0.32%) |
| `val_bpb` | 1.2367 | **1.2081** | **-2.31% (better)** | 1.2353 (-0.11%) | **1.2070** (-0.09%) |
| Training tokens (16h) | 160.37M | 158.61M | -1.09% | — | — |
| Eval wall time (s) | 806.4 | 834.5 | +3.48% | 830.5 | 841.4 |
| Train peak RSS (MB) | 4,364 | 5,132 | +768 MB | — | — |
| `write.py` speed (`T=0.8`, tok/s) | 96.8–109.2 | 93.2–95.8 | -4% to -12% | — | — |
| `write.py` peak RSS (MB) | 1,398 | 1,447 | +49 MB | — | — |

### Canonical `knowledge-en-part-2` (`mixing.py`) at 16h vs 4h

`evaluation.improvement` (positive is better) comparing the 16-hour arms alone, with each model's own continuous caches (`solo mixing.py models`), and as a 2-model ensemble (`scale16h_base + scale16h_count_out`, using `scale16h_base`'s continuous caches per `side_by_side`):

| Model | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs 16h `base` | KE2 vs same-arm 4h | KE2 vs 4h `base` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16h `base` (alone) | 1.9985 | 1.8599 | 1.5162 | 1.1233 | 1.3231 | 1.3894 | +0.00% | +9.56% | +9.56% |
| **16h decoupled `--count-output` (alone)** | **1.9628** | **1.7771** | **1.4908** | **1.0995** | **1.2689** | **1.3669** | **+2.22%** | **+7.34%** | **+11.55%** |
| 16h `base` (+ own continuous caches) | 1.9923 | 1.8481 | 1.4917 | 1.1218 | 1.3130 | 1.3810 | +0.00% | +8.66% | +8.66% |
| **16h decoupled `--count-output` (+ own caches)** | **1.9526** | **1.7700** | **1.4689** | **1.0984** | **1.2617** | **1.3601** | **+2.13%** | **+6.60%** | **+10.59%** |
| 16h `base` + `count_out` ensemble (+ caches) | 1.9226 | 1.7531 | 1.4511 | 1.0784 | 1.2400 | 1.3436 | +3.43% | — | — |

Using `scale16h_base`'s continuous caches in the paired `mixing.py models` invocation gives `16h count_out` `qa_bpb 1.7966` / `text 1.3593` (`+2.18%` vs `16h base`). On every individual Paloma sub-domain (`web`, `encyclopedia`, `papers`, `posts`, `books`, `news`) and all five OLMES categories, 16h decoupled `--count-output` beats 16h `base`.

### Closed-loop generation soundness (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

| Arm (16h) | `human_bpb` | `zlib_ratio` | `zlib_ratio` min–max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16h `base` (plain) | 1.4287 | 1.0971 | 0.942–1.234 | 1.5877 | 1.1113 | 1.0198 | 0.10 | 74.2 | 1,517 MB |
| 16h `base` (+ post-hoc IC) | 1.4269 | 1.0886 | 0.942–1.234 | 1.5649 | 1.0966 | 0.9982 | 0.15 | 75.8 | 1,518 MB |
| **16h decoupled `--count-output` (plain)** | **1.4063** | **1.0741** | **0.971–1.202** | **1.4954** | **1.0633** | **0.9875** | 0.05 | 70.2 | 2,102 MB |
| **16h decoupled `--count-output` (+ post-hoc IC)** | **1.4045** | **1.0755** | **0.936–1.274** | **1.4561** | **1.0361** | **0.9871** | 0.05 | 65.3 | 2,104 MB |

All four 16-hour checks reported `zero_prob_targets = 0`, `non_finite_steps = 0`, and `max_logprob_norm_err <= 8e-7`.

## Findings

- **End-to-end mixture loss rejected (4h)**: optimizing the neural backbone directly through `-(log((1 - λ) p_neural + λ p_count))` scales the backbone gradient by `(1 - λ) p_neural / p_mix`. Wherever corpus n-grams predict frequent lexical tokens, `p_count` absorbs loss and starves the neural backbone (`count_gates` collapsed from `[0.947, 0.447, 0.155]` to `[0.863, -0.026, 0.002]`), improving `qa_bpb` (-0.95%) at the cost of `math_bpb` (+1.67%) and `val_bpb` (+0.58%).
- **Decoupled `--count-output` wins decisively at both 4h and 16h**: routing pure neural NLL gradients to the backbone and mixture-loss gradients exclusively to `count_out_gate` via `_CombineGrads` eliminated residual-gate collapse at 4h (`count_gates = [0.9388, 0.3651, 0.1468]`) and scaled cleanly to 16h (`count_gates = [0.7026, 0.1858, 0.0697]`; `count_out_gate.weight` `feat_mean_abs = 0.5728` vs `hidden_mean_abs = 0.0469`, `bias = [3.7239, -0.6381, -0.3889, 0.387, 0.2965, 0.1261, 0.003]`).
- **2x-compute-equivalent gain at 16h despite -1.09% fewer tokens**: at 16h (~160M tokens), decoupled `--count-output` with the 200M COUNT table beats the matched 16h no-COUNT baseline by **`+2.22%` alone (`+2.13%` with own continuous caches)** on canonical `knowledge-en-part-2` (`qa_bpb -2.96%`, `math_bpb -2.12%`, `code_bpb -4.10%`, `val_bpb -2.31%`, improving all 12 OLMES + Paloma sub-categories). In [training-length.md](training-length.md), doubling width-384 training from 16h to 32h gained `+2.24%` alone (`+2.14%` with caches), so the 200M COUNT + decoupled output stack is worth roughly a full 2x doubling of training compute at 16h.
- **Why the relative margin narrows from `+4.57%` (4h) to `+2.22%` (16h)**: the COUNT table size stayed fixed at 200M tokens while training tokens grew 4x (`41.8M -> 158.6M`), shrinking the table-to-training token ratio from `4.8x` to `1.26x`. Correspondingly, the neural backbone's own scaling (`+9.56%` 4h->16h on `base`) absorbed part of the 200M table's head start, and the learned `count_gates` smoothly down-weighted from `[0.939, 0.365, 0.147]` to `[0.703, 0.186, 0.070]`. Follow-up 4-hour paired verification with a 5x larger `1B`-token table (`count-v2x16k-1b-f6`, `--count-table-mmap`) confirmed an additional `+1.73%` alone (`+1.76%` own-cached, `code -3.96%`, `stem_qa -3.21%`) over matched 200M with zero throughput or `write.py` RSS penalty ([count-table.md](count-table.md)).
- **Better closed-loop generation calibration at 16h**: on `generation_check.py` (`T=1.0`, [generation-check.md](generation-check.md)), 16h decoupled `--count-output` moved `zlib_ratio` closer to human text (`1.0741` vs `1.0971` for 16h `base`, min `0.971`), tightened `self_vs_human_bpb` (`1.0633` vs `1.1113`), and kept `self_bpb_late_ratio` drift-free (`0.9875` vs `1.0198`) at 70.2 tok/s (-5.4% vs `base`).
- **Post-hoc `--in-context-cache` (`max_weight=0.55`) needs scale-aware retuning**: at 16h, the fixed analytical default (`max_weight=0.55`) still helped `qa_bpb` (`-0.52%` on `base`, `-0.40%` on `count_out`) and `val_bpb` (`-0.11%` / `-0.09%`), but regressed both `math_bpb` (`+0.14%` / `+0.31%`) and `code_bpb` (`+0.24%` / `+0.32%`) once the base model reached `~1.10–1.32 bpb`. Tuning `max_weight` or adding entropy-aware gating is a cheap post-hoc follow-up on the saved 16h checkpoints.
- **Complementary ensembling signal**: pairing 16h `base` + 16h `count_out` adds a further `+1.33%` over 16h `count_out` (+ own caches) (`+3.43%` over 16h `base`), confirming genuine diversity between dense neural and COUNT-augmented trajectories.
