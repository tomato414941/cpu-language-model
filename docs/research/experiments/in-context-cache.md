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

## Post-hoc retuning for 16-hour checkpoints: causal online log-odds hedge (2026-12-14)

As noted in [count-output.md](count-output.md), the original static post-hoc default (`max_weight=0.55`, fixed analytical gate curve) helped 4-hour models across suites, but at 16 hours it regressed both `math_bpb` (`+0.305%` on `scale-16h-count-out-decoupled`, `+0.138%` on `scale-16h-base-native`) and `code_bpb` (`+0.321%` / `+0.241%`). We diagnosed the mechanism and retuned post-hoc `--in-context-cache` on frozen 16-hour checkpoints using only `selection-05cd62cea5a690b1` plus Paloma validation (`9,647,714` positions across `26,669` windows; reserve selection untouched).

### Diagnosis and ablations

1. **Per-order failure mode**: on 16-hour checkpoints, orders `2..5` in math and code had high false-match rates relative to the stronger neural backbone (for example on `count-out-decoupled` code, orders `2..4` alone caused `+527.3` nats of regression at fixed `lam=0.04..0.14`, whereas optimal static `lam*` was `0.01..0.03`). Long exact matches (`order >= 12`) remained strongly helpful (`-562.6` nats on math, `-6,481` nats on Paloma).
2. **Static grid and fitted `GateTable` (strict EVEN-fit / ODD-holdout)**: lowering static `max_weight` from `0.55` to `0.25` reduced the regression (`imp +0.141% -> +0.190%` on `count-out-decoupled`), and fitting a 96-parameter suite-balanced `GateTable` on EVEN windows reached `imp +0.238%` (`+0.307%` on `base-native`), but any static schedule still traded off Paloma/QA gains against short math/code regressions.
3. **Causal per-document online log-odds hedge (adopted)**: modulating the analytical prior weight `lam_0` by a per-document causal log-odds bias `b_t` (`logit(lam_eff) = logit(lam_0) + b_t`, updated causally from the observed previous token's base vs cache probability via `b_{t+1} = clip(b_t + rate * (p_cache_share - lam_eff), -logit_bound, logit_bound)` and reset at every `BOS`) beat both the static grid and the 96-parameter fitted `GateTable` with only 3 fixed scalars (`max_weight=0.45`, `rate=2.0`, `init_bias=-1.0`, `logit_bound=4.0`). Implemented natively in `native/context_cache.c` (`context_cache_online_lambda_v1`), `in_context_cache.py` (`GateTable`, `IncrementalInContextState`, `InContextCachePredictor`), `score.py`, `write.py` (using the target-only prefill fast path both alone and stacked with `--alpha-table`), and `generation_check.py`. Built-in `GPTConfig` training defaults (`DEFAULT_MAX_WEIGHT=0.55`) remain unchanged; `--in-context-cache-rate 0` recovers static gating (`init_bias=0.0`).
4. **Entropy-adaptive gating probe (decisive NO-GO)**: tested on a 240-window balanced slice (`183,258` tokens, `92,500` scored tokens) of `count-out-decoupled` with strict EVEN/ODD holdout.
   - Speed: scoring target-only (`target_all`) took `13.60 s` versus `13.64 s` for baseline `target_scored` (`1.00x`, zero overhead for online IC), whereas computing full-vocabulary logits for Shannon entropy took `44.73 s` (**`3.28x` slower**).
   - Accuracy: EVEN grid search selected `a_ent = 0.0` for both static and online gating. On ODD holdout, plain online IC (`r=2.0, b0=-1.0`, no entropy) achieved `+0.166%` vs `-0.022%` for old static IC and `+0.159%` for online+entropy. Rejected.

### End-to-end `score.py` results on frozen 16-hour checkpoints (`selection-05cd62cea5a690b1`, `context=2048`)

#### `scale-16h-count-out-decoupled` (200M COUNT + decoupled `--count-output`)

| Mode | `qa_bpb` | `math_bpb` | `code_bpb` | `val_bpb` |
|---|---:|---:|---:|---:|
| Baseline | `1.811187` | `1.099519` | `1.268881` | `1.208107` |
| Old static IC (`mw=0.55, r=0, b=0`) | `1.804010` (`-0.396%`) | `1.102874` (`+0.305%`) | `1.272948` (`+0.321%`) | `1.206993` (`-0.092%`) |
| **New online IC (`mw=0.45, r=2, b=-1`)** | **`1.799648`** (`-0.637%`) | **`1.098557`** (`-0.088%`) | `1.269230` (`+0.027%`) | **`1.206653`** (`-0.120%`) |
| `+ alpha-128m` alone | `1.811131` (`-0.003%`) | `1.099667` (`+0.013%`) | `1.245701` (`-1.827%`) | `1.208319` (`+0.018%`) |
| **New online IC + `alpha-128m` (stacked)** | **`1.799583`** (`-0.641%`) | **`1.098705`** (`-0.074%`) | **`1.246030`** (`-1.801%`) | **`1.206869`** (`-0.102%`) |

#### `scale-16h-base-native` (no COUNT)

| Mode | `qa_bpb` | `math_bpb` | `code_bpb` | `val_bpb` |
|---|---:|---:|---:|---:|
| Baseline | `1.866515` | `1.123286` | `1.323096` | `1.236683` |
| Old static IC (`mw=0.55, r=0, b=0`) | `1.856737` (`-0.524%`) | `1.124839` (`+0.138%`) | `1.326286` (`+0.241%`) | `1.235267` (`-0.115%`) |
| **New online IC (`mw=0.45, r=2, b=-1`)** | **`1.853205`** (`-0.713%`) | **`1.121273`** (`-0.179%`) | `1.323261` (`+0.012%`) | **`1.235000`** (`-0.136%`) |
| `+ alpha-128m` alone | `1.866334` (`-0.010%`) | `1.123504` (`+0.019%`) | `1.290903` (`-2.433%`) | `1.236872` (`+0.015%`) |
| **New online IC + `alpha-128m` (stacked)** | **`1.853018`** (`-0.723%`) | **`1.121492`** (`-0.160%`) | **`1.291014`** (`-2.425%`) | **`1.235194`** (`-0.120%`) |

Key findings:

- **Strict 4/4 suite dominance over old static IC** on both checkpoints: on `count-out-decoupled`, online IC beat static IC by `-0.242%` on `qa_bpb`, `-0.391%` on `math_bpb` (turning a `+0.305%` regression into a `-0.088%` gain), `-0.292%` on `code_bpb` (12x smaller overhead), and `-0.028%` on `val_bpb`; on `base-native`, it beat static IC by `-0.190% / -0.317% / -0.228% / -0.022%`.
- **100% additive stacking with `alpha-128m`**: stacking online IC with `--alpha-table runs/alpha-128m` improved **all four suites simultaneously** over baseline on both checkpoints (`qa -0.641%`, `math -0.074%`, `code -1.801%`, `val -0.102%` on `count-out-decoupled`; `qa -0.723%`, `math -0.160%`, `code -2.425%`, `val -0.120%` on `base-native`). Full 109-task + 1M-token `val_bpb` evaluation took `318.1 s` (`+ic`) and `336.2–337.1 s` (`+ic +alpha`) on an 8-vCPU host.

### End-to-end closed-loop `generation_check.py` (`count-out-decoupled`, 20 Paloma val prompts × 256 tokens, `T=1.0`)

| Mode | `human_bpb` | `zlib_ratio` (`min`) | `self_bpb_late_ratio` | `max_logprob_norm_err` | `zero_prob / non_finite` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | `1.4063` | `1.0741` (`0.9705`) | `0.9875` | `1e-06` | `0 / 0` | `108.79` | `2,107 MiB` |
| `+ --in-context-cache` (online) | `1.4047` | `1.0740` (`0.9719`) | `0.9794` | `1e-06` | `0 / 0` | `106.11` (`-2.5%`) | `2,107 MiB` (`+0`) |
| `+ --alpha-table alpha-128m` | `1.4057` | `1.0700` (`0.9705`) | `0.9549` | `1e-06` | `0 / 0` | `102.93` (`-5.4%`) | `2,226 MiB` (`+119`) |
| **`+ --in-context-cache --alpha-table alpha-128m`** | **`1.4041`** | `1.0718` (`0.9725`) | `0.9587` | `1e-06` | `0 / 0` | `100.07` (`-8.0%`) | `2,227 MiB` (`+120`) |

Prompt-only updates during generation preserved full closed-loop stability (no repetition loops, exact normalization, zero non-finite steps) while keeping stacked online IC + online alpha above `100 tok/s` thanks to target-only prefill.
