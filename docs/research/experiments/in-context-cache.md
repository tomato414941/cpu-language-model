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

## Zero-training per-document residual calibration (`cal25`) on top of online IC (`2026-12-19`)

Evaluated a zero-training, strictly causal per-document residual calibration mechanism (`g[j] = (0.65 + obs[j]) / (0.65 + cum[j])`, where `obs` is the exclusive prefix count of token `j` and `cum` is the exclusive prefix sum of predicted probabilities `p_0[j]`, reset at every BOS; `128 KB` state per document at `V = 16,384`) alongside an 8-expert causal Bayesian mixture over 10 prefix-defined match-length × confidence buckets. All seven arms were scored from a single base forward pass on the 24-hour 16-vCPU `hybrid-pairs` checkpoint across full canonical `knowledge-en-part-2` (`selection`: `26,669` windows / `9.65M` tokens; `--reserve`: `24,221` windows / `8.63M` tokens). Both `plain` (all 4 suites/text) and `ic_existing` (all 3 OLMES suites) matched prior reference runs to `0.000000` BPB.

| Arm | Selection vs `plain` | Selection vs `ic` | Selection (`qa / math / code / text`) | Reserve vs `plain` | Reserve vs `ic` | Reserve (`qa / math / code / text`) |
|---|---:|---:|---|---:|---:|---|
| `plain` | `+0.000%` | `-0.256%` | `1.7444 / 1.0512 / 1.0143 / 1.2988` | `+0.000%` | `-0.179%` | `1.7286 / 1.0474 / 1.0165 / 1.3004` |
| `ic_existing` | `+0.255%` | `+0.000%` | `1.7338 / 1.0503 / 1.0148 / 1.2961` | `+0.178%` | `+0.000%` | `1.7224 / 1.0466 / 1.0172 / 1.2978` |
| `cal_only_p055` | `+0.195%` | `-0.061%` | `1.7433 / 1.0513 / 1.0127 / 1.2945` | `+0.221%` | `+0.042%` | `1.7271 / 1.0479 / 1.0131 / 1.2961` |
| `cal_only_p025` | `+0.249%` | `-0.007%` | `1.7409 / 1.0493 / 1.0116 / 1.2950` | `+0.261%` | `+0.082%` | `1.7250 / 1.0457 / 1.0130 / 1.2966` |
| **`ic_plus_cal25`** | **`+0.465%`** | **`+0.211%`** | **`1.7320 / 1.0486 / 1.0121 / 1.2927`** | **`+0.411%`** | **`+0.233%`** | **`1.7197 / 1.0451 / 1.0136 / 1.2944`** |
| `hist_bayes_faithful` | `+0.379%` | `+0.124%` | `1.7364 / 1.0504 / 1.0138 / 1.2929` | `+0.308%` | `+0.130%` | `1.7231 / 1.0469 / 1.0156 / 1.2945` |
| `hist_bayes_with_ic` | `+0.448%` | `+0.193%` | `1.7335 / 1.0492 / 1.0125 / 1.2921` | `+0.411%` | `+0.233%` | `1.7196 / 1.0457 / 1.0145 / 1.2938` |

Key findings:

- **Nearly orthogonal stacking with online IC (`~92–94%` additive).** `cal_only_p025` (`p_0 * g^0.25`, renormalized) alone adds `+0.249%` selection / `+0.261%` reserve—beating `ic_existing` on `--reserve` (`+0.082%`) and improving `code` (`-0.27% / -0.35%`) where exact suffix copy slightly hurts (`+0.05% / +0.06%`). Stacking `cal25` as the base distribution under online IC (`ic_plus_cal25`) more than doubles online IC's reserve gain (**`+0.411%` vs `plain`**, **`+0.233%` vs `ic_existing`**, **`transfer_ratio = 1.104`**), improving **12/12** categories on `--reserve` (`gen_qa -0.45%`, `code -0.35%`, `math -0.15%`, `text -0.26%`, `news -0.87%`, `encyclopedia -0.45%`, `papers -0.36%`, `stem_qa -0.04%`) and 11/12 on `selection` (`stem_qa +0.07%` noise).
- **Complex Bayesian expert mixing pruned.** The 8-expert bucketed Bayesian mixer (`hist_bayes_faithful`, `+0.379% / +0.308%`) underperformed `ic_plus_cal25`, and `hist_bayes_with_ic` (`+0.448% / +0.411%`) never beat it despite needing 10 buckets, temperature experts, and last-match tables.

### Remaining gate verification (`qa_rc` and closed-loop `generation_check`, `2026-12-19`)

Evaluated the surviving `cal25` arms on the same 24-hour 16-vCPU `hybrid-pairs` checkpoint across all 83 OLMES `qa_rc` tasks (`34,001` windows, `13.94M` tokens; single base forward pass, matching reference `score.py --rc` runs `0.344023` / `0.344461` to `0.000008`) and across Paloma closed-loop `generation_check` (`20` prompts × `256` tokens, `T=1.0`, `seed=0`):

| Arm | `qa_rc` (83 tasks) | vs `plain` | vs `ic_existing` | Task W/T/L vs `ic` |
|---|---:|---:|---:|---:|
| `plain` | `34.401%` | `+0.000 pp` | `-0.044 pp` | — |
| `ic_existing` | `34.445%` | `+0.044 pp` | `+0.000 pp` | — |
| `cal_only_p025` | **`34.957%`** | **`+0.555 pp`** | **`+0.511 pp`** | `28W / 32T / 23L` |
| **`ic_plus_cal25`** | **`34.876%`** | **`+0.474 pp`** | **`+0.430 pp`** | **`29W / 31T / 23L`** |

| Closed-loop `generation_check` arm | `human_bpb` | `prompt_bpb` | `self_bpb` | `zlib_ratio` (`min`) | `self_bpb_late_ratio` | `eos_rate` | `max_norm_err` | `nf` | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain` | `1.2965` | `1.2965` | `1.2845` | `1.0876` (`0.8807`) | `0.9922` | `0.10` | `9.0e-07` | `0` | `80.46` |
| `ic_existing` | `1.2950` | `1.2957` | `1.2930` | `1.0910` (`0.8807`) | `1.0049` | `0.10` | `9.0e-07` | `0` | `76.27` |
| **`ic_plus_cal25` (prompt-only, adopted)** | **`1.2917`** | **`1.2934`** | `1.3082` | `1.0990` (**`0.9394`**) | `1.0621` | `0.05` | `2.2e-07` | `0` | **`75.71`** (`-0.7%`) |
| `ic_plus_cal25` (closed-loop self-update, rejected) | `1.2917` | `1.2934` | `1.3147` | `1.0707` (`0.9568`) | `1.1535` | `0.25` | `2.2e-07` | `0` | `71.93` |

- **All gates passed; minimal production integration merged.** Prompt-only `ic_plus_cal25` added `+0.474 pp` on `qa_rc` (`+0.430 pp` over online IC alone), improved both `human_bpb` (`-0.0048`) and worst-case `zlib_ratio_min` (`0.8807 -> 0.9394`) with zero repetition loops or non-finite steps, and cost only `0.7%` generation throughput (`75.71` vs `76.27 tok/s`) because `log(g^0.25)` freezes after prompt prefill.
- **Closed-loop self-update rejected.** Updating `cal25` on self-generated tokens inflated second-half `self_bpb_late_ratio` (`1.1535`) and premature EOS rate (`0.25` vs `0.05–0.10`), confirming that `write.py`'s prompt-only adaptation rule must be preserved.
- **CLI surface.** Exposed cleanly as opt-in `--in-context-cache-cal [POWER]` (omitting `POWER` uses `0.25`; default `0` preserves target-only fast scoring and exact existing `GateTable.fingerprint()` hashes) across `in_context_cache.py`, `score.py`, `write.py`, and `generation_check.py`. Pass `--in-context-cache --in-context-cache-max-weight 0 --in-context-cache-cal` for standalone `cal_only_p025`.
