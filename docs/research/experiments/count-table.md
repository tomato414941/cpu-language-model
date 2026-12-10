# Precomputed COUNT n-gram table and post-hoc in-context cache

Run on 2026-12-05. Does gating candidate hints from a precomputed 200M-token COUNT n-gram table (`count_table.py`, `learn.py --count-table`) into the residual stream improve a 4-hour CPU model, and does stacking a writing-safe post-hoc in-context suffix cache (`score.py --in-context-cache`) add further gains without extra training or RAM?

## Setup

Both training arms used `hybrid-pairs`, width 384, 10 layers, the `v2x16k` tokenizer, the same 24-part nine-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server (commit `b38dc8f`). Both 4-hour points were scored on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`) with context length 2048.

The COUNT table (`count-v2x16k-200m`, 595 MiB on disk, 19.5M rows across 1..5-grams with `floor=4`, `k=8`) was built from 200M tokens read through the overlap-filtered `source()` pipeline across the same nine sources, skipping 20,000 to 650,000 early documents per source so its documents do not overlap either the 4-hour training data or held-out evaluation tasks.

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | Baseline (4h) | + 200M COUNT (4h) | + Post-hoc in-context cache | COUNT vs baseline | Cache vs COUNT |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | 2.0443 | 1.9652 | 1.9499 | -3.87% | -0.78% |
| `math_bpb` | 1.2777 | 1.2498 | 1.2461 | -2.18% | -0.30% |
| `code_bpb` | 1.6309 | 1.5301 | 1.5307 | -6.18% | +0.04% |
| `val_bpb` | 1.3521 | 1.3078 | 1.3038 | -3.28% | -0.30% |
| Eval time (s) | 852.3 | 867.2 | 872.5 | +1.7% | +0.6% |
| Train peak RSS (MB) | 4,970 | 5,704 | — | +734 MB | — |
| Write peak RSS (MB) | 1,398 | 2,041 | 2,041 | +643 MB | +0 MB |
| Cached `write.py` (tok/s) | 49.90 | 50.97 | 53.62 | — | — |

## Notes

- Learned `count_gates` moved from `[0.1, 0.1, 0.1]` to `[0.947, 0.447, 0.155]` across input, mid-layer, and output residual sites.
- Due to host throughput variation between the two sequential 4-hour windows, the COUNT arm read 36.01M tokens (step 2,198; ~2,536 tok/s) versus 34.49M tokens for the baseline (step 2,105; ~2,274 tok/s; +4.4% tokens). Based on [training-length.md](training-length.md) (-1.5% to -2.2% BPB per 2x tokens), a +4.4% token gap accounts for roughly 0.1% to 0.2% BPB, far smaller than the -2.2% to -6.2% improvement across all four suites.
- Post-hoc `--in-context-cache` (`max_order=16`, `max_weight=0.55`, analytical default gates, prompt-only updates during `write.py`) improved `qa_bpb` (-0.78%), `math_bpb` (-0.30%), and `val_bpb` (-0.30%) at +0.6% eval time and +0 MB RSS, while `code_bpb` stayed flat (+0.04%) on short coding prompts.
- Adopted: precomputed COUNT table is promoted into the new 4-hour baseline for evaluating the next CPU-native architecture candidates (`--exit-layer`/`--deep-loops`, `--code-syntax`, `--mlp-blocks`, and trainable `--in-context-cache`).

## 5x COUNT table scaling (`count-v2x16k-1b-f6`, mmap, Round 2 kernels)

Run on 2026-12-09/10 (commit `170c7e8`). Does scaling the precomputed COUNT table corpus 5x from 200M tokens (`595 MiB`, `19.5M` rows, `floor=4`) to 1B tokens (`1.60 GiB`, `53.6M` rows, `floor=6`) via `--count-table-mmap` deliver further FLOP-free quality gains on top of Round 2 native CPU kernels and decoupled `--count-output` without throughput or single-prompt RSS regression?

### Setup

Both sequential 4-hour arms ran on the same 4-vCPU server (`OMP_NUM_THREADS=4`, 7.6 GiB RAM, commit `170c7e8`) with identical settings: `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the same 24-part nine-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998 --count-table-mmap --count-output`:

1. **R2 200M mmap control**: `runs/ab-4h-r2-count200m-mmap/points/00004.000h` using `count-v2x16k-200m` (`594.6 MiB`, `19,484,610` rows across 1..5-grams: `16k / 2.90M / 6.88M / 5.72M / 3.97M`, `floor=4`, `k=8`).
2. **R2 1B-f6 mmap treatment**: `runs/ab-4h-r2-count1b-f6-mmap/points/00004.001h` using `count-v2x16k-1b-f6` (`1.60 GiB`, `53,621,278` rows across 1..5-grams: `16k / 5.98M / 18.30M / 17.32M / 12.00M`, `floor=6`, `k=8`, built in 33m16s wall time / `1,487s` read from 1,000,000,000 tokens with identical 9-source weights and identical non-overlapping `skipped_documents` per source).

Both 4-hour points were evaluated on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`, context 2048) via `score.py` (plain and post-hoc `--in-context-cache`), `mixing.py` (solo own-cache and paired KE2), `generation_check.py` (`T=1.0`, 20 Paloma prefixes, 256 tokens), and `write.py` (`T=0.8`, 160 tokens, 3 prompts).

### Results (`score.py`, throughput, memory, and learned gates)

The measure is bits per UTF-8 byte (lower is better). Round 1 4-hour decoupled 200M (`353c6de`, from [count-output.md](count-output.md)) is included as a reference to separate Round 2 kernel speedup from the 5x COUNT table gain.

| Metric | R1 4h 200M (`353c6de`, ref) | R2 4h 200M mmap (`170c7e8`) | **R2 4h 1B-f6 mmap (`170c7e8`)** | **1B-f6 vs 200M (paired R2)** | R2 1B-f6 vs R1 200M |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` (plain) | 1.9384 | 1.9383 | **1.9021** | **-1.87% (better)** | -1.87% |
| `math_bpb` (plain) | 1.2231 | 1.2067 | **1.1945** | **-1.01% (better)** | -2.34% |
| `code_bpb` (plain) | 1.4985 | 1.4705 | **1.4122** | **-3.96% (better)** | -5.76% |
| `val_bpb` (plain) | 1.2866 | 1.2786 | **1.2505** | **-2.20% (better)** | -2.81% |
| `qa_bpb` (+ post-hoc IC) | 1.9247 | 1.9243 | **1.8906** | **-1.75% (better)** | -1.77% |
| `math_bpb` (+ post-hoc IC) | 1.2211 | 1.2056 | **1.1930** | **-1.05% (better)** | -2.30% |
| `code_bpb` (+ post-hoc IC) | 1.4998 | 1.4715 | **1.4128** | **-3.99% (better)** | -5.80% |
| `val_bpb` (+ post-hoc IC) | 1.2833 | 1.2756 | **1.2477** | **-2.19% (better)** | -2.77% |
| Training steps / tokens (4h) | 41.76M | 2,863 / 46.91M | **2,920 / 47.84M** | +1.99% tokens | +14.6% tokens |
| Train throughput (avg / median, range tok/s) | ~2,900 | 3,258 / 3,293 (3,030–3,440) | **3,322 / 3,327** (3,076–3,506) | +1.0% median (no mmap slowdown) | +14.6% |
| Train peak RSS (MB) | 5,072 | 5,000 | 6,023 | +1,023 MB (0 B swap) | +951 MB |
| `score.py` plain wall time (s) | 662.4 | 732.6 | **675.4** | -7.8% (host variance) | +2.0% |
| `write.py` speed (`T=0.8`, 3 prompts, tok/s) | — | 83.2–89.6 | **90.8–94.7** | No slowdown (1.4s load) | — |
| `write.py` peak RSS (MB) | 1,447 | 1,447 | **1,447** | **+0 MB** | +0 MB |
| Learned `count_gates` | `[0.939, 0.365, 0.147]` | `[0.924, 0.327, 0.136]` | **`[1.017, 0.473, 0.170]`** | Higher at all 3 sites | — |
| `count_out_gate` `feat_mean_abs` / `hidden` | — | `0.3278` / `0.0356` | **`0.3861`** / `0.0356` | +17.8% feature weight | — |

### Canonical `knowledge-en-part-2` (`mixing.py`, all 5 OLMES + 6 Paloma domains)

`evaluation.improvement` (positive is better) comparing the two paired Round 2 arms alone, with each model's own continuous caches (`solo mixing.py models`), with shared control caches (paired `mixing.py models`), and as a 2-model ensemble:

| Model (4h) | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs R2 `200M` | KE2 vs R1 `200M` | KE2 vs Pre-COUNT 4h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 `200M` mmap (alone) | 2.1173 | 1.8774 | 1.6091 | 1.2067 | 1.4705 | 1.4387 | +0.00% | +0.64% | +5.18% |
| **R2 `1B-f6` mmap (alone)** | **2.0494** | **1.8597** | **1.5865** | **1.1945** | **1.4122** | **1.4192** | **+1.73%** | **+2.36%** | **+6.81%** |
| R2 `200M` mmap (+ own caches) | 2.0971 | 1.8567 | 1.5708 | 1.2012 | 1.4472 | 1.4243 | +0.00% | +0.43% | +4.72% |
| **R2 `1B-f6` mmap (+ own caches)** | **2.0316** | **1.8423** | **1.5393** | **1.1894** | **1.3913** | **1.4047** | **+1.76%** | **+2.19%** | **+6.39%** |
| R2 `200M` + `1B-f6` ensemble (+ caches) | 2.0181 | 1.8034 | 1.5217 | 1.1661 | 1.3729 | 1.3898 | +2.99% | — | — |

Using `r2_count200m`'s continuous caches in the paired `mixing.py models` invocation gives `r2_count1b_f6` `qa_bpb 1.8760` / `math_bpb 1.1873` / `code_bpb 1.3907` / `text 1.4040` (`+1.82%` vs `r2_count200m` cached), and `r2_count1b_f6` **alone (no continuous caches)** beats `r2_count200m` **with continuous caches** by `+0.59%`. Every one of the 11 OLMES and Paloma sub-domains improved (`1B-f6` vs `200M`, alone / own-cached): `code -3.96% / -3.86%`, `stem_qa -3.21% / -3.13%`, `encyclopedia -2.39% / -2.52%`, `books -1.68% / -1.69%`, `gen_qa -1.41% / -2.01%`, `web -1.36% / -1.40%`, `papers -1.31% / -1.37%`, `posts -1.17% / -1.10%`, `math -1.01% / -0.99%`, `nonstem_qa -0.95% / -0.78%`, `news -0.25% / -0.42%`.

### Closed-loop generation soundness (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

| Arm (4h R2 mmap) | `human_bpb` | `zlib_ratio` | `zlib_ratio` min–max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 `200M` mmap (plain) | 1.4983 | 1.0988 | 0.990–1.259 | 1.5018 | 1.0023 | 1.0458 | 0.15 | 65.3 | 2,100 MB |
| **R2 `1B-f6` mmap (plain)** | **1.4478** | 1.1270 | 0.939–1.282 | 1.5702 | 1.0845 | **0.9950** | 0.10 | **68.9** | 2,836 MB |

Both runs reported `zero_prob_targets = 0`, `non_finite_steps = 0`, and `max_logprob_norm_err <= 8.5e-7`.

### Findings (5x COUNT scaling)

- **Clean decomposition of Round 2 kernels vs 5x COUNT table**: holding the 200M table fixed, Round 2 native kernels (`170c7e8` vs R1 `353c6de`) delivered `+12.3%` more 4-hour tokens (`41.76M -> 46.91M`) for `+0.64%` alone (`+0.43%` own-cached) on canonical KE2. Scaling the COUNT table 5x (`200M -> 1B-f6`) on the same Round 2 code added a further **`+1.73%` alone (`+1.76%` own-cached, `+1.82%` paired-cached)**—nearly 3x the kernel speedup gain. Combined, Round 2 + `1B-f6` gains `+2.36%` alone (`+2.19%` own-cached) over Round 1 4h decoupled 200M (roughly a full 2x compute doubling per [training-length.md](training-length.md)) and beats the 3-model Round 1 4h ensemble (`base + count_native + count_out_decoupled`) by `+0.83%` with a single model.
- **Token-jitter confounder check**: this was a single sequential paired 4-hour run per arm; host variance gave the `1B-f6` arm `+1.99%` more training tokens (`47.84M` vs `46.91M`). Per [training-length.md](training-length.md) (`1.5–2.2%` BPB per 2x tokens), `+1.99%` tokens explains only `~0.04–0.06%` BPB—less than 1/30th of the `+1.73%` KE2 win and 11-for-11 sub-domain sweep.
- **Largest gains in long-tail technical, code, and factual domains**: tripling 3/4/5-gram table coverage (`2.75x` total rows, `3.03x` 4-grams, `3.02x` 5-grams) produced the largest drops on `code` (`-3.96%`), `stem_qa` (`-3.21%`), and `encyclopedia` (`-2.39%`). The model increased its own reliance on the larger table across every residual site (`count_gates [0.924, 0.327, 0.136] -> [1.017, 0.473, 0.170]`) and on the output mixture (`count_out_gate` feature weight `+17.8%`).
- **Zero throughput or single-prompt RSS penalty from `--count-table-mmap`, with a clear RAM ceiling for the next step**: the `1.60 GiB` mmap table showed no paging stalls (`0 B` swap), no training slowdown (`3,327` vs `3,293` median tok/s), no `write.py` slowdown (`90.8–94.7` tok/s, `1.4s` load), and `+0 MB` `write.py` peak RSS (`1,447 MB`). Training peak RSS rose `+1,023 MB` (`5,000 -> 6,023 MB`) on 7.6 GiB RAM (~1.6 GiB headroom left) and 20-prompt batch `generation_check.py` peak RSS rose `+736 MB` (`2,100 -> 2,836 MB`). Scaling further to 3B–5B+ tokens uncompressed will therefore require either compact table packing or a >=16–32 GiB RAM host.
- **Generation soundness trade-offs**: `1B-f6` improved `human_bpb` by `-3.37%` (`1.4983 -> 1.4478`) and removed late-sequence drift (`self_bpb_late_ratio 1.0458 -> 0.9950`) at `68.9 tok/s`, while `zlib_ratio` rose slightly (`1.0988 -> 1.1270`, min `0.939`) and `self_vs_human_bpb` widened slightly (`1.0023 -> 1.0845`). At 4h (~48M tokens), `write.py` text remains incoherent; 16h+ scaling with `1B-f6` is the next check.
- **Adopted**: `count-v2x16k-1b-f6` with `--count-table-mmap` and decoupled `--count-output` replaces `count-v2x16k-200m` as the default COUNT baseline on 8 GiB+ CPU hosts.
