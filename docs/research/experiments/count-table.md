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

## Lossless compact COUNT table format (`compact-v2`)

Run on 2026-12-10. The 1B-token `flat-v1` table (`1.60 GiB`) left only 1.6 GiB of RAM headroom on a 7.6 GiB server during training. The `compact-v2` format reduces table size and resident memory by more than 2x while returning bit-exact identical candidates and probabilities to `flat-v1`.

### Format and tooling

`count_table.py` accepts `--format compact-v2` to write the compact format directly during a build, and `--pack <src>` to convert an existing `flat-v1` directory without recounting tokens. `CountTable` reads `manifest.json` and loads either `flat-v1` or `compact-v2` transparently.

For each n-gram order from 1 to 5, `compact-v2` replaces fixed 32-byte rows with four arrays:

1. A bucket directory (`buckets_<n>.npy`, `uint32`) indexed by the top 16 to 22 bits of the 64-bit history hash, paired with sorted 32-bit suffix keys (`keys_<n>.npy`, `uint32`).
2. A 64-byte block index (`blocks_<n>.npy`) covering 56 rows per block. Each block holds one `uint64` byte offset into the entry stream and 56 `uint8` row lengths.
3. A contiguous entry byte stream (`entries_<n>.npy`, `uint8`) storing only non-empty continuations. Continuations in the top 63 hot tokens use 1 byte plus a 1-byte quantized score. All other tokens use 2 bytes plus a 1-byte quantized score.

Native C kernels in `native/count_lookup.c` implement both encoding (`count_encode_chunk`) and lookup (`count_lookup_compact*`), matched by a Python reference implementation in `count_table.py`.

### Benchmark (`count-v2x16k-200m`, `mmap=True`)

Measured on `count-v2x16k-200m` (`19,484,610` rows across 1 to 5-grams, `k=8`) on an 8-vCPU Linux host (`OMP_NUM_THREADS=4`, 5 idle cores, `nice -n 19`) using held-out tokens from `data-v2x16k` across 5 interleaved rounds. Order hit rates on the held-out batch were `100.0%` (1-gram), `91.80%` (2-gram), `56.47%` (3-gram), `24.49%` (4-gram), and `10.55%` (5-gram).

| Metric | `flat-v1` | `compact-v2` | Comparison |
|---|---:|---:|---:|
| Disk size (19.48M rows) | 594.63 MiB | 256.74 MiB | 2.316x smaller |
| Bytes per row | 32.00 B | 13.82 B | -56.8% |
| Pack time (`--pack`) | — | 4.15 s | 901 MiB peak RSS, 0 swaps |
| Held-out parity errors | 0 | 0 | Bit-exact (`raw`, `last`, `mmap`) |
| Warm 64-batch peak RSS (`VmHWM`) | 824.25 MB | 487.03 MB | -337.22 MB (2.24x lower table RSS) |
| Single-prompt peak RSS (`VmHWM`, 160 steps) | 341.53 MB | 293.17 MB | -48.36 MB (load 31.1 ms vs 3.7 ms) |
| Batch lookup (`B=16, T=512, raw=True`) | 5.025 ms (4.871–5.466) | 5.588 ms (5.409–5.778) | +0.563 ms (0.899x) |
| Batch lookup (`B=16, T=512, raw=False`) | 4.564 ms (4.177–4.860) | 5.124 ms (5.046–5.802) | +0.560 ms (0.891x) |
| Training step (`w384l10`, `B=16, T=512`, `--count-output`) | 2,047.2 ms (2,024.5–2,119.9) | 2,041.6 ms (1,979.3–2,097.9) | Lookup is 0.25% vs 0.27% of step |
| Single-token lookup (`B=1, T=512, last=True, raw=True`) | 34.57 us (p99 58.85 us) | 69.11 us (p99 109.77 us) | +34.54 us (~0.3% of 11 ms decode step) |

Compact file breakdown on `count-v2x16k-200m`: `entries` `157.92 MiB`, `keys` `74.33 MiB`, `blocks` `21.24 MiB`, and `buckets` `3.25 MiB` (`bucket_bits` 16, 17, 18, 18, 17 for orders 1 to 5). Separate-process RSS probes started from a `215.1 MB` Python and PyTorch base. Training loss on `w384l10` matched identically (`22.078271` across all 3 rounds).

### Findings (`compact-v2`)

- **No measurable end-to-end speed penalty.** COUNT lookup is single-threaded C and consumes `0.27%` of a `w384l10` training step (`5.59 ms` out of `2,042 ms`). The `+0.56 ms` batch delta is `0.027%` of a training step, and the `+34.5 us` single-token delta (mostly Python FFI validation across 5 orders) is `~0.3%` of a `write.py` token step at `90 tok/s`.
- **Fits 3B to 5B token tables on 8 GiB hosts.** At `13.82 B/row`, packing `count-v2x16k-1b-f6` (`53.62M` rows, `1.60 GiB` flat) projects to roughly `0.7 GiB` (`707 MiB` at `13.82 B/row`), saving about `0.9 GiB` of RAM. A 5B-token table (`~150M` rows, `~4.47 GiB` flat) projects to roughly `2.0 GiB` (`1.93 GiB` at `13.82 B/row`), fitting inside an 8 GiB RAM machine without swap.
- **Full load-time corruption checks.** `_CompactLayout.load` validates every block's base offset and row-length sum in bounded 65,536-block chunks (`31.1 ms` on 200M rows) and rejects truncated, misaligned, or out-of-range tables before lookup.
- **Next step.** Pack `count-v2x16k-1b-f6` after the 16-hour run finishes, verify RSS headroom on the 4-vCPU server, and build 3B to 5B token tables directly with `--format compact-v2`.

## 16-hour scaling with Round 2 kernels and the 1B-f6 COUNT table

Run on 2026-12-10 and 2026-12-11 (commit `170c7e8`). Does the 4-hour gain from Round 2 native CPU kernels and the 5x larger `count-v2x16k-1b-f6` table hold after 16 hours of training (~191M tokens), and how close does a single 16-hour CPU run come to the 128-hour `w384l10` checkpoint?

### Setup

The 16-hour run (`runs/scale-16h-r2-count1b-f6-mmap/points/00016.001h`, commit `170c7e8`) used the same 4-vCPU, 7.6 GiB RAM server (`OMP_NUM_THREADS=4`, `--workers 1`) and recipe as the Round 1 16-hour arms in [count-output.md](count-output.md): `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 24-part nine-source mix, `--rate 0.25 --decay-over 16 --until 16 --eval-at 4 8 16 --average 0.998 --count-table runs/count-v2x16k-1b-f6 --count-table-mmap --count-output`.

Training completed step `11,685` at `16.001h` after reading `191,447,040` tokens (`191.45M`). Intermediate points saved at `4.001h` (`step 2,855`, `46.78M` tokens, peak RSS `6,031 MB`) and `8.001h` (`step 5,701`, `93.41M` tokens, peak RSS `6,031 MB`). The 16-hour point was evaluated on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`, context 2048) with `score.py` (plain and post-hoc `--in-context-cache`), `mixing.py` (solo and paired against the 128-hour `w384l10` checkpoint), `generation_check.py` (`T=1.0`, 20 Paloma prefixes, 256 tokens), and `write.py` (`T=0.8`, 160 tokens, 3 prompts).

### Results (`score.py`, throughput, memory, and learned gates)

The measure is bits per UTF-8 byte (lower is better). Round 1 16-hour arms (`5f20a9f`, from [count-output.md](count-output.md)) are shown as references.

| Metric | R1 16h no-COUNT `base` (`5f20a9f`) | R1 16h `200M` (`5f20a9f`) | **R2 16h `1B-f6` mmap (`170c7e8`)** | **R2 `1B-f6` vs R1 `200M`** | R2 `1B-f6` vs R1 `base` |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` (plain) | 1.8665 | 1.8112 | **1.7844** | **-1.48% (better)** | -4.40% |
| `math_bpb` (plain) | 1.1233 | 1.0995 | **1.0792** | **-1.85% (better)** | -3.93% |
| `code_bpb` (plain) | 1.3231 | 1.2689 | **1.2282** | **-3.21% (better)** | -7.17% |
| `val_bpb` (plain) | 1.2367 | 1.2081 | **1.1798** | **-2.34% (better)** | -4.60% |
| `qa_bpb` (+ post-hoc IC) | 1.8567 | 1.8040 | **1.7744** (-0.56%) | **-1.64% (better)** | -4.43% |
| `math_bpb` (+ post-hoc IC) | 1.1248 | 1.1029 | **1.0828** (+0.34%) | **-1.82% (better)** | -3.73% |
| `code_bpb` (+ post-hoc IC) | 1.3263 | 1.2729 | **1.2326** (+0.36%) | **-3.17% (better)** | -7.06% |
| `val_bpb` (+ post-hoc IC) | 1.2353 | 1.2070 | **1.1789** (-0.08%) | **-2.33% (better)** | -4.57% |
| Training steps and tokens (16h) | 9,788 / 160.37M | 9,681 / 158.61M | **11,685 / 191.45M** | +20.70% tokens | +19.38% tokens |
| Train throughput (avg / median, range tok/s) | — | — | **3,326 / 3,359** (3,003 to 3,521) | — | — |
| Train peak RSS (MB) | 4,364 | 5,132 | 6,041 | +909 MB (0 B swap) | +1,677 MB |
| `score.py` plain wall time (s) | 806.4 | 834.5 | **648.1** | -22.3% | -19.6% |
| `score.py` + post-hoc IC wall time (s) | 830.5 | 841.4 | **659.5** | -21.6% | -20.6% |
| `write.py` speed (`T=0.8`, 3 prompts, tok/s) | 96.8 to 109.2 | 93.2 to 95.8 | **94.1 to 100.0** | 1.3 to 1.4 s load | — |
| `write.py` peak RSS (MB) | 1,398 | 1,447 | **1,447** | **+0 MB** | +49 MB |
| Learned `count_gates` | — | `[0.703, 0.186, 0.070]` | **`[0.851, 0.199, 0.070]`** | Higher input and mid gates | — |
| `count_out_gate` `feat_mean_abs` / `hidden` | — | `0.5728` / `0.0469` | `0.4967` / `0.0446` | `bias[0] = 3.6263` | — |

### Canonical `knowledge-en-part-2` (`mixing.py`, all 5 OLMES + 6 Paloma domains)

`evaluation.improvement` (positive is better) comparing the 16-hour arms and the 128-hour pre-loop `w384l10` checkpoint (`whole-128h-r025-w384l10-v2x16k`, `1,225M` tokens, from [model-size.md](model-size.md)):

| Model | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs R1 16h `200M` | KE2 vs R1 16h `base` | KE2 vs 128h `w384l10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 16h `base` (alone) | 1.9985 | 1.8599 | 1.5162 | 1.1233 | 1.3231 | 1.3894 | — | +0.00% | — |
| R1 16h `200M` (alone) | 1.9628 | 1.7771 | 1.4908 | 1.0995 | 1.2689 | 1.3669 | +0.00% | +2.22% | — |
| **R2 16h `1B-f6` mmap (alone)** | **1.9400** | **1.7450** | **1.4643** | **1.0792** | **1.2282** | **1.3440** | **+1.82%** | **+3.99%** | **-1.20%** |
| 128h `w384l10` (alone) | 1.9819 | 1.7593 | 1.4330 | 1.0467 | 1.2086 | 1.3229 | — | — | +0.00% |
| R1 16h `base` (+ own caches) | 1.9923 | 1.8481 | 1.4917 | 1.1218 | 1.3130 | 1.3810 | — | +0.00% | — |
| R1 16h `200M` (+ own caches) | 1.9526 | 1.7700 | 1.4689 | 1.0984 | 1.2617 | 1.3601 | +0.00% | +2.13% | — |
| **R2 16h `1B-f6` mmap (+ own caches)** | **1.9313** | **1.7379** | **1.4449** | **1.0781** | **1.2174** | **1.3381** | **+1.80%** | **+3.89%** | **-1.18%** |
| 128h `w384l10` (+ own caches) | 1.9706 | 1.7509 | 1.4176 | 1.0460 | 1.1993 | 1.3170 | — | — | +0.00% |
| 128h `w384l10` + R2 16h `1B-f6` ensemble (+ caches) | 1.8949 | 1.6926 | 1.3957 | 1.0226 | 1.1532 | 1.2939 | — | — | **+2.36%** |

Compared with R1 16h `200M`, R2 16h `1B-f6` improved every OLMES and Paloma sub-domain (alone and with own continuous caches): `code` (-3.21% and -3.52%), `encyclopedia` (-2.74% and -2.68%), `books` (-2.07% and -2.06%), `math` (-1.85% and -1.84%), `nonstem_qa` (-1.81% and -1.81%), `web` (-1.80% and -1.78%), `papers` (-1.78% and -1.68%), `gen_qa` (-1.78% and -1.63%), `posts` (-1.26% and -1.21%), `stem_qa` (-1.16% and -1.09%), and `news` (-0.63% and -0.77%). Without continuous caches, R2 16h `1B-f6` alone beat R1 16h `200M` with continuous caches by `+1.27%`. With own caches, the single R2 16h `1B-f6` model also beat the 2-model R1 16h ensemble (`base + 200M`, from [count-output.md](count-output.md)) by `+0.47%`. Against its own 4-hour checkpoint (`ab-4h-r2-count1b-f6-mmap`), 16 hours gained `+6.84%` alone and `+6.23%` with own caches. Paired with `w384l10`'s continuous caches in `mixing.py models`, R2 16h `1B-f6` scored `qa_bpb 1.7680`, `math_bpb 1.0770`, `code_bpb 1.2169`, and `text 1.3360` (`-1.03%` against 128h `w384l10`).

### Closed-loop generation soundness (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

| Arm (16h) | `human_bpb` | `zlib_ratio` | `zlib_ratio` min to max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 16h `200M` (plain, ref) | 1.4063 | 1.0741 | 0.971 to 1.202 | 1.4954 | 1.0633 | 0.9875 | 0.05 | 70.2 | 2,102 MB |
| R1 16h `200M` (+ post-hoc IC, ref) | 1.4045 | 1.0755 | 0.936 to 1.274 | 1.4561 | 1.0361 | 0.9871 | 0.05 | 65.3 | 2,104 MB |
| **R2 16h `1B-f6` mmap (plain)** | **1.3672** | 1.0701 | **0.520** to 1.239 | 1.4546 | 1.0639 | 0.9703 | 0.05 | 69.1 | 2,803 MB |
| **R2 16h `1B-f6` mmap (+ post-hoc IC)** | **1.3658** | 1.0748 | **0.520** to 1.227 | 1.4682 | 1.0749 | 0.9941 | 0.05 | 68.7 | 2,805 MB |

Both R2 16h runs reported `zero_prob_targets = 0`, `non_finite_steps = 0`, and `max_logprob_norm_err <= 7.5e-7`.

### Findings (16-hour Round 2 and `1B-f6` scaling)

- **The 5x COUNT and Round 2 gain holds at 16 hours.** Across 191.45M training tokens, R2 16h `1B-f6` beat R1 16h `200M` by `+1.82%` alone (`+1.80%` with own caches) and beat R1 16h `base` by `+3.99%` alone (`+3.89%` with own caches), with gains in every OLMES and Paloma sub-domain. This single 16-hour run compares both Round 2 kernels (`+20.70%` tokens over R1 `200M`) and the 5x table together rather than holding tokens constant. In the paired 4-hour decomposition above, about one quarter of the combined `+2.36%` gain came from Round 2 kernels and about three quarters came from the 5x COUNT table.
- **Sustained reliance on the larger table.** Even after 191.45M training tokens, the model kept a higher input residual gate than R1 16h `200M` (`count_gates = [0.851, 0.199, 0.070]` versus `[0.703, 0.186, 0.070]`). Scaling from 4 hours to 16 hours stayed strong at `+6.84%` alone and `+6.23%` with own caches, compared with `+7.34%` and `+6.60%` on R1 `200M`.
- **One 16-hour run surpasses the historical 64-hour `w384l10` level and beats 128-hour `w384l10` on QA.** Against `whole-128h-r025-w384l10-v2x16k` (8x longer wall time, `1,225M` tokens), R2 16h `1B-f6` trails by `-1.20%` alone (`-1.18%` own-cached, `-1.03%` with the 128-hour model's caches). It beats the 128-hour model on `stem_qa` (`1.9400` versus `1.9819`, `-2.11%`), `nonstem_qa` (`1.7450` versus `1.7593`, `-0.81%`), and `qa_bpb` (`1.7844` versus `1.8052`, `-1.15%`). Because `w384l10` at 128 hours beat 64 hours by roughly `+1.9%` ([training-length.md](training-length.md), [model-size.md](model-size.md)), the 16-hour R2 `1B-f6` model sits above the pre-loop 64-hour `w384l10` baseline. Ensembling 128h `w384l10` with R2 16h `1B-f6` adds `+2.36%` over 128h `w384l10` with caches.
- **Closed-loop generation and `write.py` caveats.** Open-loop `human_bpb` on the 20 Paloma prefixes dropped `-2.78%` from R1 16h `200M` (`1.4063` to `1.3672`), and 19 of 20 prompts stayed calibrated (`zlib_ratio` `0.997` to `1.239` plain, `0.989` to `1.227` with post-hoc `--in-context-cache`). One web prompt (`web:mc4/mc4#1`) entered a `" Tweet"` repetition loop both plain and with post-hoc `--in-context-cache` (`zlib_ratio = 0.5197`, `self_bpb_late_ratio = 0.0043` plain and `0.0141` with cache). Querying the repeated `" Tweet"` token sequence in `count-v2x16k-1b-f6` returned zero matches at orders 3 to 5 and only generic tokens (`<= 3.7%`) at orders 1 and 2, so the loop came from neural self-reinforcement rather than COUNT table pollution. In `write.py` at `T=0.8` (`94.1` to `100.0 tok/s`, `1,447 MB` peak RSS), the code prompt (`def merge_sorted(a, b):`) also looped on `def merge_sorted(a, b): a`, while prose prompts were more fluent than at 4 hours but still drifted off topic.
- **Post-hoc `--in-context-cache` (`max_weight=0.55`) repeats the 16-hour trade-off.** Adding the fixed analytical cache helped `qa_bpb` (`-0.56%`) and `val_bpb` (`-0.08%`) at `+11.4 s` eval time, but regressed `math_bpb` (`+0.34%`) and `code_bpb` (`+0.36%`). Retuning `max_weight` or adding entropy-based gating on the saved 16-hour checkpoint requires no retraining.
- **Zero mmap slowdown and clear next step.** Training held `3,359` median tok/s at `6,041 MB` peak RSS with `0 B` swap across all 16 hours, and `score.py` dropped `22.3%` in wall time (`834.5 s` to `648.1 s`). With 16-hour scaling verified on `1B-f6`, the next step is to pack `count-v2x16k-1b-f6` into `compact-v2` and build a 3B to 5B token `compact-v2` COUNT table for a 4-hour A/B test.


## 1B-f6 compact verification and 3B build design

On 2026-12-12, packed `runs/count-v2x16k-1b-f6` into the separate
`runs/count-v2x16k-1b-f6-compact` directory with `count_table.py --pack`
at `d39e4df`. The 4-vCPU machine had 7,937,220 KiB RAM and no swap.
Packing all 53,621,278 rows took 12.08 s and peaked at 1,923.0 MiB RSS.

| Measurement | flat-v1 | compact-v2 |
|---|---:|---:|
| Array files, bytes | 1,715,883,096 | 859,843,163 |
| Allocated directory size, KiB | 1,675,704 | 839,780 |
| Array bytes per row | 32.00 | 16.04 |
| mmap constructor, ms | 4.09 | 96.59 |
| Warm lookup peak RSS, MiB | 1,895.6 | 1,079.4 |
| Eight training updates including checkpoint, peak RSS, MiB | 5,926.3 | 5,060.8 |
| Physical RAM minus training peak RSS, GiB | 1.78 | 2.63 |
| Single-prompt write.py peak RSS, MiB | 1,447.7 | 1,520.6 |

Each native mmap layout ran in a fresh process with four OpenMP threads.
Constructor times are single observations after imports. The compact loader
validates block offsets and bucket boundaries. Warm lookup used 64 raw
16 × 512 batches from the start of held-out FineWeb-Edu with the v2x16k
tokenizer and BOS. Comparing native outputs byte by byte gave zero differences
in token IDs and floating-point values across 524,288 batch positions and
1,024 separate single-sequence last-token queries, each in both raw and
scaled modes. This checks sampled lookups across all orders.

Training used the prior 4h recipe with mmap, count output and one worker,
stopping via SIGTERM at update eight (131,072 tokens). Peak RSS fell by
865.6 MiB. The headroom calculation excludes other processes and kernel
memory. Short runs do not establish the full 4h peak. The 16h checkpoint
generated identical output for “The history of science” at temperature 0.8,
seed 0 and 160 tokens. Single-prompt peak RSS **rose** by 72.9 MiB.
The measured disk ratio was 1.996×, below the 200M result of 2.316×.

### 3B-f6 feasibility

Keep the 1B document skips and floor 6. The prior 16h checkpoint consumed
fewer documents than each skip. Estimates below extrapolate overlap-filtered
file samples using parquet row counts or uncompressed gzip bytes, then
subtract the skipped document count times the 1B run's mean tokens per
document. File starts can be unrepresentative. The build records exact
post-skip totals in `sources.*.available_tokens` and actual usage in `tokens`.

| Source | Documents skipped | Estimated available, M tokens | Initial quota, M tokens |
|---|---:|---:|---:|
| common-pile | 420,000 | 631 | 783 |
| finemath-4plus | 150,000 | 332 | 391 |
| infiwebmath-4plus | 150,000 | 290 | 391 |
| wikipedia | 70,000 | 421 | 130 |
| pes2o | 25,000 | 908 | 130 |
| stackexchange | 80,000 | 1,063 | 130 |
| project-gutenberg | 20,000 | 694 | 130 |
| cccc | 50,000 | 399 | 130 |
| fineweb-edu | 650,000 | 1,708 | 783 |

With `--inventory --fill-from-last`, exhausted sources transfer only their
shortfall to FineWeb-Edu. No source wraps. Compare the final shares before
interpreting the 4h pair, since a shift in corpus composition will confound
a pure size comparison. Both arms use compact mmap and the original 24-part
training mix, which also includes news.

Two workers and 32 balanced parts give a mean of 93.75M candidate pairs
per part (715 MiB per int64 buffer before BOS filtering). A frequent token
can make a part larger. Counting uses 1,048,576-token chunks. A disposable
187,695,104-token repeated-input pilot with two parts and two workers took
40.84 s and peaked at 2.0 GiB for the unit. It exercised comparable pair
buffers but far fewer unique histories than the real corpus. The full build
also holds rows for one order and its sorting permutation (about 2.05 GiB
at 55M rows, before transient copies). The 5.59 GiB temporary uint16 file
is reclaimable when mapped for counting. Allow about 2.4 GiB more for staged
output at linear 1B scaling. These are estimates, not measured full-build
peaks. The detached job has a 6.5 GiB memory limit including file cache.

### 3B-f6 build results and training memory check

On 2026-12-12, the detached `runs/count-v2x16k-3b-f6-compact` build completed
cleanly at `46f747b` under the 6.5 GiB cgroup limit (`10:59:42` to `14:10:55`
UTC, `3h 11m 13s` wall time, `5h 45m 18s` CPU time, `6.0 GiB` cgroup peak
memory including page cache, `0 B` swap). Tokenization and full post-skip
inventory across all nine sources took `8,784.2 s` (`2h 26m 24s`); counting
all five orders took `2,668.8 s` (`44m 29s`: order 1 `418.9 s`, order 2
`484.5 s`, order 3 `575.3 s`, order 4 `599.3 s`, order 5 `590.8 s`).

| Order | Rows (`3B-f6`) | Entry bytes |
|---|---:|---:|
| 1 | 16,364 | 311,069 |
| 2 | 11,593,194 | 154,382,550 |
| 3 | 47,224,233 | 565,313,550 |
| 4 | 53,983,737 | 571,556,106 |
| 5 | 39,800,776 | 359,357,650 |
| **Total** | **152,618,304** | **2,463,343,495 total array bytes** |

Total array size is `2,463,343,495` bytes (`2,349.23 MiB`, `2,405,704 KiB`
allocated on disk), or `16.14 B/row`. Relative to `1B-f6` `compact-v2`
(`53,621,278` rows, `859,843,163` bytes), tripling tokens multiplied rows by
`2.846×` and bytes by `2.865×`.

Measured post-skip corpus inventory totaled `6,458,938,254` tokens (`6.459B`):

| Source | Nominal share | Available post-skip (M) | Used in `3B-f6` (M) | Actual share | vs initial quota (M) |
|---|---:|---:|---:|---:|---:|
| common-pile | 26.09% | 593.2 | 593.2 | 19.77% | -189.5 |
| finemath-4plus | 13.04% | 411.0 | 391.3 | 13.04% | 0.0 |
| infiwebmath-4plus | 13.04% | 351.6 | 351.6 | 11.72% | -39.7 |
| wikipedia | 4.35% | 219.9 | 130.4 | 4.35% | 0.0 |
| pes2o | 4.35% | 905.9 | 130.4 | 4.35% | 0.0 |
| stackexchange | 4.35% | 1,130.6 | 130.4 | 4.35% | 0.0 |
| project-gutenberg | 4.35% | 715.1 | 130.4 | 4.35% | 0.0 |
| cccc | 4.35% | 400.8 | 130.4 | 4.35% | 0.0 |
| fineweb-edu | 26.09% | 1,730.9 | 1,011.7 | 33.72% | +229.1 |
| **Total** | **100.00%** | **6,458.9** | **3,000.0** | **100.00%** | **0.0** |

`finemath-4plus` exceeded its `332M` estimate and met its full `391.3M` quota;
only `common-pile` (`-189.5M`) and `infiwebmath-4plus` (`-39.7M`) ran dry,
transferring `229.1M` tokens (`7.64%` of the table) to `fineweb-edu` (`33.72%`
vs `26.09%` nominal). `wikipedia` had `219.9M` post-skip tokens (below the
`421M` estimate, still above its `130.4M` quota).

Before launching the paired 4-hour A/B run, a 36-update (`589,824`-token)
training smoke check ran the same 4-hour `learn.py` recipe against
`runs/count-v2x16k-3b-f6-compact` with `--count-table-mmap --count-output` on
the 4-vCPU, `7,751 MiB` RAM, zero-swap machine, stopping cleanly via SIGTERM
with an interrupt checkpoint. Process `VmHWM` / `ru_maxrss` peaked at
`6,611.7 MiB` (`6,770,384 KiB`). At step 36, `RssAnon` was `3,596.7 MiB` and
`RssFile` was `2,468.7 MiB` (clean page-cache-backed mmap and libraries), with
`3,044 MiB` kernel `available` memory (`4,706 MiB` used, `0 B` swap). Training
throughput across steps 8 to 36 held `3,011` to `3,206 tok/s` (median
`3,120 tok/s`), confirming that the `2.29 GiB` 3B `compact-v2` table stays
resident during training without swap or thrashing. The paired 4-hour A/B
pipeline (`ab-4h-r2-count1b-f6-compact` versus `ab-4h-r2-count3b-f6-compact`)
started immediately afterward with a `7,296 MiB` unit memory ceiling.

## 3x COUNT table scaling (`count-v2x16k-3b-f6-compact`, paired 4-hour A/B)

Run on 2026-12-12 and 2026-12-13 (commit `a68dc3e`). Does scaling the
`compact-v2` COUNT table 3x from `1B-f6` (`820.0 MiB` array bytes, `53.62M`
rows) to `3B-f6` (`2,349.2 MiB` / `2.29 GiB` array bytes, `152.62M` rows) add
further FLOP-free quality gains on top of Round 2 kernels and decoupled
`--count-output` while staying within a 7.6 GiB RAM, zero-swap ceiling?

### Setup

Both sequential 4-hour arms ran back-to-back on the same 4-vCPU, `7,751 MiB`
RAM, zero-swap Linux server (`OMP_NUM_THREADS=4`, `--workers 1`, systemd
`MemoryMax=7296M`, commit `a68dc3e`) with identical settings: `hybrid-pairs`,
width 384, 10 layers, `v2x16k`, the 24-part nine-source mix, `--rate 0.25
--decay-over 4 --until 4 --eval-at 4 --average 0.998 --count-table-mmap
--count-output`:

1. **R2 `1B-f6` compact control**: `runs/ab-4h-r2-count1b-f6-compact/points/00004.001h` using `runs/count-v2x16k-1b-f6-compact` (`820.0 MiB` array bytes, `53,621,278` rows, nominal nine-source shares).
2. **R2 `3B-f6` compact treatment**: `runs/ab-4h-r2-count3b-f6-compact/points/00004.000h` using `runs/count-v2x16k-3b-f6-compact` (`2,349.2 MiB` array bytes, `152,618,304` rows; actual shares in the inventory table above).

Both 4-hour checkpoints were evaluated on `selection-05cd62cea5a690b1`
(`knowledge-en-part-2`, context 2048) with `score.py` (plain and post-hoc
`--in-context-cache`), `mixing.py` (solo own-cache and paired KE2),
`generation_check.py` (`T=1.0`, 20 Paloma prefixes, 256 tokens), and
`write.py` (`T=0.8`, 160 tokens, 3 prompts).

### Results (`score.py`, throughput, memory, and learned gates)

The measure is bits per UTF-8 byte (lower is better). The prior Round 2 4-hour
`1B-f6` `flat-v1` arm (`170c7e8`) is included as a reference for `compact-v2`
full-run memory savings and 4-hour run-to-run variance. RSS figures are
process `ru_maxrss / 1024` (MiB).

| Metric | R2 4h `1B-f6` `flat-v1` (`170c7e8`, ref) | R2 4h `1B-f6` `compact-v2` (`a68dc3e`) | **R2 4h `3B-f6` `compact-v2` (`a68dc3e`)** | **`3B-f6` vs `1B-f6` (paired compact)** |
|---|---:|---:|---:|---:|
| `qa_bpb` (plain) | 1.9021 | 1.9186 | **1.9135** | **-0.26% (better)** |
| `math_bpb` (plain) | 1.1945 | 1.1973 | **1.1858** | **-0.96% (better)** |
| `code_bpb` (plain) | 1.4122 | 1.4147 | **1.3771** | **-2.66% (better)** |
| `val_bpb` (plain) | 1.2505 | 1.2492 | **1.2190** | **-2.42% (better)** |
| `qa_bpb` (+ post-hoc IC) | 1.8906 | 1.9014 (-0.90%) | **1.8936** (-1.04%) | **-0.41% (better)** |
| `math_bpb` (+ post-hoc IC) | 1.1930 | 1.1954 (-0.16%) | **1.1837** (-0.17%) | **-0.98% (better)** |
| `code_bpb` (+ post-hoc IC) | 1.4128 | 1.4152 (+0.03%) | **1.3778** (+0.05%) | **-2.64% (better)** |
| `val_bpb` (+ post-hoc IC) | 1.2477 | 1.2465 (-0.22%) | **1.2163** (-0.22%) | **-2.42% (better)** |
| Training steps / tokens (4h) | 2,920 / 47.84M | 2,985 / 48.91M | **2,993 / 49.04M** | +0.27% tokens |
| Train throughput (avg / median, range tok/s) | 3,322 / 3,327 (3,076–3,506) | 3,396 / 3,420 (3,187–3,481) | **3,407 / 3,422** (3,220–3,483) | +0.1% median (no slowdown) |
| Train peak RSS (MiB) | 6,023 | 5,207 (median 4,727) | **6,652** (median 6,333) | +1,445 MiB (0 B swap) |
| `score.py` plain / + IC wall time (s) | 675.4 / — | 640.3 / 637.0 | 655.8 / 652.7 | +2.4% / +2.5% |
| `write.py` speed (`T=0.8`, 3 prompts, tok/s) | 90.8–94.7 (1.4 s load) | 92.1–100.9 (1.4 s load) | 89.6–92.3 (1.6 s load) | Mild decode slowdown |
| `write.py` peak RSS (MiB) | 1,447 | 1,520 | 1,642 | +122 MiB |
| Learned `count_gates` | `[1.017, 0.473, 0.170]` | `[1.0730, 0.3851, 0.1840]` | **`[1.0616, 0.5544, 0.2052]`** | Mid +44.0%, output +11.5% |
| `count_out_gate` `feat_mean_abs` / `hidden` / `bias[0]` | `0.3861` / `0.0356` / — | `0.3899` / `0.0351` / `3.7332` | **`0.4104`** / `0.0353` / `3.7193` | +5.26% feature weight |

### Canonical `knowledge-en-part-2` (`mixing.py`, all 5 OLMES + 6 Paloma domains)

`evaluation.improvement` (positive is better) comparing the paired `compact-v2`
arms alone, with each model's own continuous caches (`solo mixing.py models`),
and as a 2-model ensemble:

| Model (4h R2 `compact-v2`) | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs `1B-f6` compact |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1B-f6` compact (alone) | 2.0840 | 1.8660 | 1.5801 | 1.1973 | 1.4147 | 1.4179 | +0.00% |
| **`3B-f6` compact (alone)** | 2.0974 | **1.8362** | 1.5900 | **1.1858** | **1.3771** | **1.4021** | **+0.95%** |
| `1B-f6` compact (+ own caches) | 2.0615 | 1.8429 | 1.5410 | 1.1911 | 1.3932 | 1.4035 | +0.00% |
| **`3B-f6` compact (+ own caches)** | 2.0721 | **1.8190** | 1.5439 | **1.1802** | **1.3569** | **1.3877** | **+0.98%** |
| `3B-f6` + `1B-f6` ensemble (+ caches) | 2.0304 | 1.7963 | 1.5142 | 1.1595 | 1.3381 | 1.3727 | **+2.34%** (+1.37% vs `3B-f6`) |

In the paired `mixing.py models` invocation using `3B-f6`'s continuous caches,
`1B-f6` scored `qa_bpb 1.8883`, `math_bpb 1.1903`, `code_bpb 1.3917`, and
`text 1.4026` (`3B-f6` leads by `+0.91%`; `1B-f6` prints as `-0.92%` on `3B-f6`).
Nine of the 11 OLMES and Paloma sub-domains improved (`3B-f6` vs `1B-f6`, alone
/ own-cached): `encyclopedia` (-2.71% / -2.68%), `code` (-2.66% / -2.61%),
`nonstem_qa` (-1.60% / -1.29%), `books` (-1.41% / -1.41%), `web` (-1.34% /
-1.35%), `papers` (-0.97% / -0.97%), `math` (-0.96% / -0.91%), `posts` (-0.62%
/ -0.61%), and `news` (-0.29% / -0.39%), bringing aggregate Paloma `text` down
`-1.12%` alone (`-1.13%` own-cached). Two QA categories rose slightly: `gen_qa`
(+0.62% / +0.19%) and `stem_qa` (+0.65% / +0.51%).

### Closed-loop generation soundness (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

| Arm (4h R2 `compact-v2`) | `human_bpb` | `zlib_ratio` | `zlib_ratio` min–max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1B-f6` compact (plain) | 1.4455 | 1.1061 | 0.981–1.307 | 1.5350 | 1.0619 | 1.0483 | 0.15 | 69.4 | 2,271 MiB |
| **`3B-f6` compact (plain)** | **1.4233** | **1.0757** | 0.917–1.230 | 1.5504 | 1.0893 | **1.0126** | 0.20 | 63.2 | 3,081 MiB |

Both arms reported `zero_prob_targets = 0`, `non_finite_steps = 0`, and
`max_logprob_norm_err <= 8.7e-7`.

### Findings (3x COUNT scaling and `compact-v2` training check)

- **Positive FLOP-free scaling continues at 3B tokens (`+0.95%` alone, `+0.98%` own-cached KE2).** Both arms processed virtually identical training tokens (`49.04M` vs `48.91M`, `+0.27%`, accounting for `<0.01%` BPB). Scaling rows by `2.85x` from `1B-f6` to `3B-f6` delivered another `~+1.0%` canonical KE2 gain at zero extra neural FLOPs, compared with `+1.73%` for the prior `2.75x` row jump (`200M -> 1B-f6`). The model increased its reliance on the larger table at the mid-layer residual site (`count_gates[1]: 0.3851 -> 0.5544`, `+44.0%`), output site (`0.1840 -> 0.2052`, `+11.5%`), and output mixture (`feat_mean_abs: 0.3899 -> 0.4104`, `+5.26%`).
- **Confounders: corpus-share shift and 4-hour `stem_qa` variance.** Because `common-pile` and `infiwebmath-4plus` ran dry during the 3B build, `3B-f6` shifted `7.64%` of table tokens into `fineweb-edu` (`33.72%` vs `26.09%`), which likely amplified `val_bpb` (`-2.42%`, held-out FineWeb-Edu). Even so, both dry sources still saw more total raw tokens in `3B-f6` than in `1B-f6` (`common-pile`: `593.2M` vs `260.9M`, `2.27x`; `infiwebmath-4plus`: `351.6M` vs `130.4M`, `2.70x`), and `code` (`-2.66%`) and `math` (`-0.96%`) both improved strongly. Meanwhile, 4-hour `stem_qa` shows substantial run-to-run variance: the identical `1B-f6` table scored `stem_qa 2.0494` alone on `flat-v1` (`170c7e8`) versus `2.0840` here on `compact-v2`, whereas `text` (`1.4192` vs `1.4179`), `code` (`1.4122` vs `1.4147`), `math` (`1.1945` vs `1.1973`), and `val_bpb` (`1.2505` vs `1.2492`) replicated within `0.1–0.2%`.
- **Full 4-hour `compact-v2` memory savings and zero-swap 3B headroom verified.** Full 4-hour training peak RSS on `1B-f6` dropped `-816 MiB` versus `flat-v1` (`6,023 -> 5,207 MiB`, median `4,727 MiB`), confirming the 8-update smoke check (`-865.6 MiB`). With `3B-f6` (`2.29 GiB` mapped), full 4-hour training peaked at `6,652 MiB` (median `6,333 MiB`, `0 B` swap, `644 MiB` below the `7,296 MiB` cgroup limit) with no throughput penalty (`3,422` vs `3,420` median tok/s). Evaluation overhead stayed modest: `score.py` `+2.4%`, batch `generation_check.py` `69.4 -> 63.2 tok/s` (`+810 MiB` RSS), and single-prompt `write.py` `92.1–100.9 -> 89.6–92.3 tok/s` (`+122 MiB` RSS, `1.6 s` load).
- **Clean closed-loop generation.** `3B-f6` reduced open-loop `human_bpb` by `-1.54%` (`1.4455 -> 1.4233`), moved `zlib_ratio` closer to `1.0` (`1.1061 -> 1.0757`, min `0.917`, no repetition loops), and reduced late-sequence drift (`self_bpb_late_ratio 1.0483 -> 1.0126`), with `self_vs_human_bpb` slightly higher (`1.0619 -> 1.0893`).
- **Next step.** Run a 16-hour scaling check with `count-v2x16k-3b-f6-compact` under the same `7,296 MiB` ceiling to test whether the `+0.95%` 4-hour gain persists at `~195M` tokens and narrows or closes the `-1.20%` KE2 gap between 16-hour R2 `1B-f6` and 128-hour `w384l10`.

## 16-hour 3B-f6 compact-v2 scaling and alpha-memory overlay (`scale-16h-r2-count3b-f6-compact`)

Run on 2026-12-13 and 2026-12-14 (training at commit `a68dc3e`, zero-training `--alpha-table` overlay at commit `d07092c`). Tests whether the 4-hour `+0.95%` canonical `knowledge-en-part-2` gain from scaling the `compact-v2` COUNT table 3x (`1B-f6` to `3B-f6`) holds at 16 hours under the `7,296 MiB` RAM ceiling, and measures the zero-training overlay of the `128 MiB` alpha-normalized code table (`alpha-v2x16k-128m`, see [alpha-memory.md](alpha-memory.md)) on the frozen 16-hour `3B-f6` checkpoint.

### Setup

Training ran on the same 4-vCPU, `7,751 MiB` RAM, zero-swap Linux server (`OMP_NUM_THREADS=4`, `--workers 1`, systemd `MemoryMax=7296M`, commit `a68dc3e`) with the same 16-hour recipe as `scale-16h-r2-count1b-f6-mmap`: `hybrid-pairs`, width 384, 10 layers, `v2x16k`, 24-part nine-source mix, `--rate 0.25 --decay-over 16 --until 16 --eval-at 4 8 16 --average 0.998 --count-table-mmap --count-output`, and `runs/count-v2x16k-3b-f6-compact` (`2,349.2 MiB` array bytes, `152,618,304` rows).

Training finished step `11,165` at `16.001h` after reading `182,927,360` tokens (`182.93M`). Intermediate points saved at `4.000h` (`step 2,614`, `42.83M` tokens, peak RSS `6,721 MiB`) and `8.001h` (`step 5,528`, `90.57M` tokens, peak RSS `6,721 MiB`). The `16.001h` checkpoint was evaluated on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`, context 2048) with `score.py` (plain, post-hoc `--in-context-cache`, and `--alpha-table runs/alpha-v2x16k-128m` using the default causal online log-odds hedge `prior=0.1, rate=2.0`), `mixing.py` (solo own-cache and paired against R2 16-hour `1B-f6` and 128-hour `w384l10`), `generation_check.py` (`T=1.0`, 20 Paloma prefixes, 256 tokens), and `write.py` (`T=0.8`, 160 tokens, 3 prompts). For canonical KE2 with `--alpha-table`, `mixing.predict_again` scored all `9,647,714` OLMES and Paloma positions in `21.9 s` and matched `score.py --model-alone --alpha-table` to `<= 1.21e-9` BPB (`qa_bpb` diff `1.21e-9`, `math_bpb` diff `1.34e-10`, `code_bpb` diff `4.99e-11`).

### Results (`score.py`, throughput, memory, and learned gates)

The measure is bits per UTF-8 byte (lower is better). RSS figures are process `ru_maxrss / 1024` (MiB).

| Metric | R2 16h `1B-f6` mmap (`170c7e8`) | **R2 16h `3B-f6` compact (`a68dc3e`)** | **R2 16h `3B-f6` + `alpha_128m` (`d07092c`)** | `3B-f6` vs `1B-f6` | `3B-f6` + `alpha` vs `3B-f6` |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` (plain) | 1.7844 | 1.7861 | 1.7862 | +0.10% | +0.006% |
| `math_bpb` (plain) | 1.0792 | **1.0789** | 1.0791 | -0.03% | +0.012% |
| `code_bpb` (plain) | 1.2282 | **1.2079** | **1.1915** | **-1.65% (better)** | **-1.360% (better)** |
| `val_bpb` (plain) | 1.1798 | **1.1575** | 1.1577 | **-1.90% (better)** | +0.020% |
| `qa_bpb` (+ post-hoc IC) | 1.7744 (-0.56%) | 1.7772 (-0.50%) | - | +0.16% | - |
| `math_bpb` (+ post-hoc IC) | 1.0828 (+0.34%) | 1.0818 (+0.26%) | - | -0.10% | - |
| `code_bpb` (+ post-hoc IC) | 1.2326 (+0.36%) | 1.2120 (+0.34%) | - | -1.67% | - |
| `val_bpb` (+ post-hoc IC) | 1.1789 (-0.08%) | 1.1566 (-0.08%) | - | -1.90% | - |
| Training steps / tokens (16h) | 11,685 / 191.45M | 11,165 / 182.93M | same checkpoint | -4.45% tokens | 0 extra training |
| Train throughput (avg / median, range tok/s) | 3,326 / 3,359 (3,003 to 3,521) | 3,184 / 3,210 (2,786 to 3,425) | same checkpoint | -4.44% median | - |
| Train peak RSS (MiB) | 6,041 (median 5,601, max 5,975) | 6,721 (median 5,982, max 6,599) | same checkpoint | +680 MiB (0 B swap) | - |
| `score.py` plain / + IC wall time (s) | 648.1 / 659.5 | 704.9 / 730.3 | 726.0 / - | +8.8% / +10.7% | +3.0% (+21.1 s) |
| `write.py` speed (`T=0.8`, 3 prompts, tok/s) | 94.1 to 100.0 (1.3 to 1.4 s load) | 82.0 to 92.2 (1.6 to 1.9 s load) | 64.0 to 71.0 (1.8 to 2.4 s load) | slower decode | online prefill overhead |
| `write.py` peak RSS (MiB) | 1,447 | 1,641 to 1,642 | 1,643 to 1,644 | +195 MiB | **+2 MiB** |
| Learned `count_gates` | `[0.851, 0.199, 0.070]` | **`[0.8990, 0.2797, 0.0856]`** | same checkpoint | +5.6%, +40.6%, +22.3% | - |
| `count_out_gate` `feat_mean_abs` / `hidden` / `bias[0]` | `0.4967` / `0.0446` / `3.6263` | `0.4920` / `0.0447` / `3.5683` | same checkpoint | similar output mix | - |

### Canonical `knowledge-en-part-2` (`mixing.py`, all 5 OLMES + 6 Paloma domains)

`evaluation.improvement` (positive is better) comparing the 16-hour arms alone, with each model's own continuous caches (`solo mixing.py models`), and as 2-model ensembles against 16-hour `1B-f6` and 128-hour `w384l10` (`whole-128h-r025-w384l10-v2x16k`, `1,225M` tokens):

| Model | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs 16h `1B-f6` | KE2 vs 128h `w384l10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 16h `1B-f6` mmap (alone) | 1.9400 | 1.7450 | 1.4643 | 1.0792 | 1.2282 | 1.3440 | +0.00% | -1.20% |
| **R2 16h `3B-f6` compact (alone)** | **1.9394** | 1.7475 | 1.4713 | **1.0789** | **1.2079** | **1.3332** | **+0.51%** | **-0.68%** |
| **R2 16h `3B-f6` + `alpha_128m` (alone)** | 1.9396 | 1.7475 | 1.4711 | 1.0791 | **1.1915** | 1.3334 | **+0.64%** (+0.13% vs `3B-f6`) | **-0.55%** |
| 128h `w384l10` (alone) | 1.9819 | 1.7593 | 1.4330 | 1.0467 | 1.2086 | 1.3229 | - | +0.00% |
| R2 16h `1B-f6` mmap (+ own caches) | 1.9313 | 1.7379 | 1.4449 | 1.0781 | 1.2174 | 1.3381 | +0.00% | -1.18% |
| **R2 16h `3B-f6` compact (+ own caches)** | **1.9311** | 1.7407 | 1.4478 | **1.0775** | **1.1997** | **1.3270** | **+0.53%** | **-0.64%** |
| **R2 16h `3B-f6` + `alpha_128m` (+ own caches)** | 1.9314 | 1.7408 | 1.4476 | 1.0776 | **1.1860** | 1.3273 | **+0.63%** (+0.10% vs `3B-f6`) | **-0.54%** |
| 128h `w384l10` (+ own caches) | 1.9706 | 1.7509 | 1.4176 | 1.0460 | 1.1993 | 1.3170 | - | +0.00% |
| 16h `1B-f6` + 16h `3B-f6` ensemble (+ caches) | 1.8982 | 1.7101 | 1.4217 | 1.0546 | 1.1769 | 1.3119 | **+2.02%** | - |
| 16h `1B-f6` + 16h `3B-f6` `alpha_128m` ensemble (+ caches) | 1.8983 | 1.7101 | 1.4214 | 1.0547 | 1.1664 | 1.3120 | **+2.10%** | - |
| 128h `w384l10` + 16h `3B-f6` ensemble (+ caches) | 1.8851 | 1.6858 | 1.3948 | 1.0182 | 1.1383 | 1.2846 | - | **+2.97%** |
| 128h `w384l10` + 16h `3B-f6` `alpha_128m` ensemble (+ caches) | 1.8853 | 1.6859 | 1.3947 | 1.0183 | 1.1319 | 1.2848 | - | **+3.02%** |

Compared with 16-hour `1B-f6`, 16-hour `3B-f6` improved every Paloma domain both alone and with own caches: `encyclopedia` (`1.5589` to `1.5219`, `-2.37%` alone / `-2.31%` own-cached), `books` (`1.3859` to `1.3725`, `-0.97%` / `-0.96%`), `web` (`1.3601` to `1.3475`, `-0.93%` / `-0.94%`), `news` (`1.5417` to `1.5290`, `-0.82%` / `-0.76%`), `posts` (`1.7795` to `1.7658`, `-0.77%` / `-0.75%`), and `papers` (`1.1947` to `1.1878`, `-0.58%` / `-0.63%`), lowering aggregate Paloma `text` by `-0.80%` alone (`-0.83%` own-cached). On OLMES, `code` dropped `-1.65%` alone (`-1.45%` own-cached), `stem_qa` (`-0.03%` / `-0.01%`) and `math` (`-0.03%` / `-0.06%`) stayed flat, and `nonstem_qa` (`+0.14%` / `+0.16%`) and `gen_qa` (`+0.48%` / `+0.20%`) rose slightly. Against its own 4-hour checkpoint (`ab-4h-r2-count3b-f6-compact`), 16 hours gained `+6.57%` alone and `+5.95%` with own caches.

Paired with `1B-f6`'s continuous caches in `mixing.py models`, `3B-f6` scored `qa_bpb 1.7742`, `math_bpb 1.0771`, `code_bpb 1.1965`, and `text 1.3267` (`+0.58%` over `1B-f6`), while `3B-f6 + alpha_128m` scored `qa_bpb 1.7743`, `math_bpb 1.0773`, `code_bpb 1.1834`, and `text 1.3269` (`+0.67%` over `1B-f6`). Even without continuous caches, `3B-f6 + alpha_128m` alone beat `1B-f6` with continuous caches by `+0.10%`. Paired with 128-hour `w384l10`'s caches, `3B-f6` scored `qa_bpb 1.7698`, `math_bpb 1.0764`, `code_bpb 1.1972`, `encyclopedia 1.4984`, and `text 1.3250` (`-0.48%` against 128-hour `w384l10`), and `3B-f6 + alpha_128m` scored `qa_bpb 1.7700`, `math_bpb 1.0766`, `code_bpb 1.1843` (`-1.25%` better than 128-hour `w384l10`), `encyclopedia 1.4986`, and `text 1.3253` (`-0.38%` against 128-hour `w384l10`).

### Closed-loop generation soundness (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

| Arm (16h R2) | `human_bpb` | `zlib_ratio` | `zlib_ratio` min to max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1B-f6` mmap (plain, ref) | 1.3672 | 1.0701 | **0.520** to 1.239 | 1.4546 | 1.0639 | 0.9703 | 0.05 | 69.1 | 2,803 MiB |
| `1B-f6` mmap (+ post-hoc IC, ref) | 1.3658 | 1.0748 | **0.520** to 1.227 | 1.4682 | 1.0749 | 0.9941 | 0.05 | 68.7 | 2,805 MiB |
| **`3B-f6` compact (plain)** | **1.3455** | 1.0834 | **0.936** to 1.309 | 1.4948 | 1.1110 | 1.0665 | 0.05 | 63.6 | 3,092 MiB |
| **`3B-f6` compact (+ post-hoc IC)** | **1.3444** | 1.0890 | **0.933** to 1.309 | 1.5113 | 1.1239 | 1.0530 | 0.10 | 65.6 | 3,093 MiB |

Both `3B-f6` runs reported `zero_prob_targets = 0`, `non_finite_steps = 0`, and `max_logprob_norm_err = 7.82e-7`.

### Findings (16-hour `3B-f6` scaling and alpha overlay)

- **3x COUNT scaling holds at 16 hours despite fewer training tokens.** `3B-f6` read `-4.45%` fewer tokens than 16-hour `1B-f6` (`182.93M` versus `191.45M`) because median throughput was `4.44%` lower (`3,210` versus `3,359 tok/s`). Even with fewer tokens, `3B-f6` beat `1B-f6` by `+0.51%` alone, `+0.53%` own-cached, and `+0.58%` paired on canonical KE2. It lowered `code_bpb` by `-1.65%`, `val_bpb` by `-1.90%`, and all six Paloma domains by `-0.58%` to `-2.37%`. Learned residual gates remained higher than on `1B-f6` at every site (`count_gates = [0.8990, 0.2797, 0.0856]` versus `[0.851, 0.199, 0.070]`).
- **The gap to 128-hour `w384l10` shrinks by more than half.** Compared with `whole-128h-r025-w384l10-v2x16k` (8x wall time, `1,225M` tokens), `3B-f6` cut the canonical KE2 gap from `-1.20%` (`1B-f6`) to `-0.68%` alone (`-0.64%` own-cached, `-0.48%` paired with `w384l10`'s caches). Adding the zero-training `128 MiB` `alpha-v2x16k-128m` overlay reduced the gap further to `-0.55%` alone, `-0.54%` own-cached, and `-0.38%` paired. Alone, `3B-f6 + alpha_128m` beat the 128-hour model on `qa_bpb` (`1.7862` versus `1.8052`, `-1.05%`), `code_bpb` (`1.1915` versus `1.2086`, `-1.41%`), `encyclopedia` (`1.5220` versus `1.5417`, `-1.28%`), and `news` (`1.5292` versus `1.5407`, `-0.75%`). With own caches, it beat the 128-hour model on `code_bpb` (`1.1860` versus `1.1993`, `-1.11%`).
- **Alpha memory stays orthogonal to the 3B COUNT table at `+2 MiB` `write.py` RSS.** Across all 109 `score.py` tasks, `--alpha-table runs/alpha-v2x16k-128m` lowered `code_bpb` by `-1.360%` (`1.2079` to `1.1915`), adding `+0.13%` alone and `+0.10%` own-cached on canonical KE2 at `+3.0%` eval time (`704.9 s` to `726.0 s`). Non-code drift stayed tiny (`qa_bpb +0.006%`, `math_bpb +0.012%`, `val_bpb +0.020%`), and the worst single task out of 109 was `basic_skills_arithmetic` at `+0.145%`.
- **Closed-loop generation is loop-free, and `write.py` confirmed the `common-pile` Markdown confounder.** `3B-f6` cut open-loop `human_bpb` on the 20 Paloma prefixes by `-1.59%` (`1.3672` to `1.3455`) and removed the `1B-f6` repetition loop (`zlib_ratio` minimum `0.936` plain and `0.933` with post-hoc IC, versus `0.520` on `1B-f6`). In `write.py` at `T=0.8`, however, `def merge_sorted(a, b):` continued as math prose (`a, b ∈ Z ... Biogeosciences`) both plain and with `--alpha-table`. Inspecting the 4-vCPU server's `data-v2x16k/common-pile` shards (`stack-edu-0000.json.gz` through `stack-edu-0002.json.gz`) showed `2,000/2,000` sampled documents in every shard were Markdown (the `sources.py` selector bug fixed in `e3e24c3`). Both `count-v2x16k-3b-f6-compact` (`593.2M` `common-pile` tokens) and the 16-hour training run (`25%` mix share) therefore received zero real programming code from `common-pile`.
- **Zero-swap headroom and next step.** Full 16-hour training peaked at `6,721 MiB` process RSS (logged median `5,982 MiB`, max `6,599 MiB`) with `0 B` swap under `MemoryMax=7296M`. Next step: re-download balanced real-code `common-pile` shards using the fixed `sources.py` selector, rebuild a real-code COUNT table, and run a paired 4-hour A/B test to measure real-code `COUNT` training and `--alpha-table` synergy.

## Paired 4-hour real-code `common-pile` A/B and real-code alpha synergy (`2026-12-15`)

Following the `sources.py` selector fix (`e3e24c3`), we replaced the Markdown-only `common-pile` shards on the 4-vCPU training server with eight evenly spaced `stack-edu` shards (`0000` and `0011` Markdown; `0023` C++, `0035` Go, `0047` Java, `0059` JavaScript, `0071` PHP, and `0083` Python), rebuilt a 3B `compact-v2` COUNT table on the real-code mix (`count-v2x16k-3b-f6-realcode-compact`: `3.0B` tokens with `782.6M` `common-pile` and `822.3M` `fineweb-edu`, `157,314,131` rows, `2,479.1 MB`, built in `5,115.2 s`), and built a matched `128.0 MiB` real-code alpha table (`alpha-v2x16k-128m-realcode`: `50.0M` `common-pile` tokens, `43.80M` alpha symbols, `42,242` documents, `4,194,304` rows).

We then ran a controlled paired 4-hour A/B on the exact same real-code training stream (`d07092c`, 4-vCPU `7,751 MiB` RAM AVX2 Linux host, `w384-l10` `hybrid-pairs`, `v2x16k`, 24-part nine-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998 --count-table-mmap --count-output`), swapping only the 3B COUNT table between the old Markdown table (`ab-4h-r2-realcode-count3b-oldmd`, `2,615` steps / `42.84M` tokens, peak RSS `6,702 MiB`) and the rebuilt real-code table (`ab-4h-r2-realcode-count3b-newcode`, `2,613` steps / `42.81M` tokens, peak RSS `6,428 MiB`), and compared both against the earlier 4-hour Markdown-stream baseline (`ab-4h-r2-count3b-f6-compact`, `a68dc3e`, `2,993` steps / `49.04M` tokens, peak RSS `6,652 MiB`).

### Canonical `knowledge-en-part-2` (`mixing.py models`, `selection-05cd62cea5a690b1`)

| Arm (4h, `w384-l10`, 3B `f=6` `compact-v2`) | Mode | `qa_bpb` (`stem` / `nonstem` / `gen`) | `math_bpb` | `code_bpb` | Paloma `text` | KE2 vs `newcode + alpha` |
|---|---|---|---:|---:|---:|---:|
| `prev_4h_md_stream` (`49.04M` tok, old MD stream + MD 3B) | alone | `1.9135` (`2.0974` / `1.8362` / `1.5900`) | `1.1858` | `1.3771` | `1.4021` | `-1.76%` |
| `rc_count3b_oldmd` (`42.84M` tok, real-code stream + MD 3B) | alone | `1.9079` (`2.0692` / `1.8478` / `1.5933`) | `1.2056` | `1.2616` | `1.4253` | `-1.76%` |
| `rc_count3b_oldmd` + `alpha_rc` (`128 MiB`) | alone | `1.9077` (`2.0695` / `1.8474` / `1.5928`) | `1.2055` | `1.2460` | `1.4251` | `-1.62%` |
| **`rc_count3b_newcode`** (`42.81M` tok, real-code stream + real-code 3B) | alone | **`1.8744`** (`2.0230` / `1.8232` / `1.5876`) | `1.2074` | `1.2565` | `1.4279` | `-1.42%` |
| **`rc_count3b_newcode` + `alpha_rc`** (`128 MiB`) | alone | **`1.8743`** (`2.0232` / `1.8230` / `1.5868`) | `1.2073` | **`1.2426`** | `1.4276` | **`-1.29%`** |
| `prev_4h_md_stream` | + own caches | `1.8809` (`2.0652` / `1.8169` / `1.5421`) | `1.1783` | `1.3424` | `1.3873` | `-0.32%` |
| `rc_count3b_oldmd` | + own caches | `1.8767` (`2.0450` / `1.8256` / `1.5434`) | `1.1960` | `1.2445` | `1.4070` | `-0.32%` |
| `rc_count3b_oldmd` + `alpha_rc` | + own caches | `1.8768` (`2.0453` / `1.8257` / `1.5430`) | `1.1962` | `1.2327` | `1.4071` | `-0.23%` |
| **`rc_count3b_newcode`** | + own caches | **`1.8468`** (`2.0017` / `1.8039` / `1.5422`) | `1.1993` | `1.2408` | `1.4100` | `-0.08%` |
| **`rc_count3b_newcode` + `alpha_rc`** | + own caches | **`1.8469`** (`2.0020` / `1.8040` / `1.5416`) | `1.1994` | **`1.2302`** | `1.4101` | **`+0.00%`** |

### Findings (real-code COUNT alignment and alpha orthogonality)

- **Fixing `common-pile` slashes `code_bpb` by `-8.8%` to `-9.8%` at 4 hours.** Replacing Markdown-only `common-pile` with balanced multi-language code cut standalone `code_bpb` from `1.3771` (`prev_4h_md_stream`) to `1.2616` (`-8.39%` with the old MD COUNT table), `1.2565` (`-8.76%` with the rebuilt real-code COUNT table), and `1.2426` (`-9.77%` with `+ alpha_rc`). With own continuous caches, `code_bpb` fell from `1.3424` to `1.2408` (`-7.57%`) and `1.2302` (`-8.36%` with `+ alpha_rc`).
- **Matching the COUNT table to the real-code stream also unlocks a `-1.76%` QA jump.** At identical wall time and token budget (`42.81M` vs `42.84M` tokens), `rc_count3b_newcode` beat `rc_count3b_oldmd` by `+0.34%` alone and `+0.24%` own-cached on canonical KE2, driven by a `-1.76%` drop in standalone `qa_bpb` (`1.9079` to `1.8744`, including `stem_qa -2.23%`) and `-0.40%` on `code_bpb` (`1.2616` to `1.2565`), even though the real-code 3B COUNT table allocated `19%` fewer tokens to `fineweb-edu` (`822.3M` vs `1,011.7M`). Learned residual gates also stayed higher (`count_gates = [0.9592, 0.9815, 0.0999]` vs `[0.9468, 0.9089, 0.0971]`), indicating that eliminating the train/COUNT domain mismatch prevented gate interference. Despite reading `12.7%` fewer tokens in 4 hours than `prev_4h_md_stream` (`42.81M` vs `49.04M`), `rc_count3b_newcode` beat it overall by `+0.34%` alone (`+0.24%` own-cached).
- **Real-code alpha memory remains orthogonal on top of a real-code 3B COUNT model.** Adding `alpha-v2x16k-128m-realcode` to `rc_count3b_newcode` lowered `code_bpb` by `-1.11%` alone (`1.2565` to `1.2426`, `+0.13%` KE2) and `-0.85%` own-cached (`1.2408` to `1.2302`, `+0.08%` KE2) with `<= 0.01%` drift on `qa_bpb`, `math_bpb`, `val_bpb`, and Paloma `text`. On the frozen 16-hour `3B-f6` checkpoint, `alpha-v2x16k-128m-realcode` closely matched the earlier 13-language alpha table (`code_bpb 1.1920` vs `1.1915` alone; `1.1865` vs `1.1860` own-cached).
- **Closed-loop generation stays sound on both arms.** On `generation_check.py` (`T=1.0`, 20 Paloma prefixes, 256 tokens), `rc_count3b_newcode` scored `human_bpb 1.4511`, `zlib_ratio 1.1169` (`min 0.9845`, `max 1.2512`), `zero_prob_targets = 0`, `non_finite_steps = 0`, and `max_logprob_norm_err = 7.22e-7` (vs `oldmd` `human_bpb 1.4528`, `zlib_ratio 1.1094`, `min 0.9384`).

## 8-vCPU 16-hour 8B real-code `compact-v2` flagship (`2026-12-15`)

Scaling up to an 8-vCPU `22 GiB` RAM AVX2 Linux host (`Intel Core Processor (Haswell, no TSX)`, `torch 2.9.1+cpu`), we combined three ingredients: (1) 16 evenly spaced `stack-edu` shards for `common-pile` (`0000`, `0005`, `0011`, `0017` Markdown; `0023` C++; `0029` C#; `0035` Go; `0041`, `0047` Java; `0053`, `0059` JavaScript; `0065`, `0071` PHP; `0077`, `0083` Python; `0089` Swift), (2) an 8B-token `compact-v2` COUNT table (`count-v2x16k-8b-f6-rc16-compact`, `f=6`, `k=8`, orders `1..5`), and (3) a 16-hour `w384-l10` `hybrid-pairs` training run (`scale-16h-8vcpu-rc16-count8b-f6-compact`, `--rate 0.25 --decay-over 16 --until 16 --eval-at 4 8 16 --average 0.998 --count-table-mmap --count-output --workers 1`).

### Build and training summary

- **8B `compact-v2` COUNT table (`count-v2x16k-8b-f6-rc16-compact`)**: `8.0B` tokens (`2.087B` `common-pile`, `2.087B` `fineweb-edu`, `1.043B` `finemath-4plus`, `1.043B` `infiwebmath-4plus`, `347.8M` each of `wikipedia`, `pes2o`, `stackexchange`, `project-gutenberg`, and `cccc`), `396,110,998` rows (`16,366` / `19,282,855` / `103,636,966` / `146,266,687` / `126,908,124` for orders `1..5`), `6,203.4 MB` (`6,203,400,456` bytes) on disk, built in `8,935.8 s` (`3,929.9 s` tokenization + `5,005.9 s` counting).
- **Matched 128 MiB alpha table (`alpha-v2x16k-128m-rc16`)**: `80.0M` `common-pile` tokens (`70.17M` alpha symbols, `70,849` documents, `4,194,304` rows, `128.0 MiB`).
- **16-hour 8-vCPU training (`scale-16h-8vcpu-rc16-count8b-f6-compact`)**: `24,073` steps, `394,412,032` tokens (`~6,847 tok/s` average, `6,966 tok/s` at step `24,000`), peak RSS `11,460 MiB` (`0 B` swap). Learned gates: `count_gates = [0.7218, 0.5177, 0.0427]`, `count_out_gate` `feat_mean_abs = 0.5114`, `hidden_mean_abs = 0.0575`, `bias[0] = 3.789`.

### `score.py` summary (`selection-05cd62cea5a690b1`, `context = 2048`)

| Eval configuration | `qa_bpb` | `math_bpb` | `code_bpb` | `val_bpb` | Wall time (s) |
|---|---:|---:|---:|---:|---:|
| Plain | 1.7745 | 1.0391 | 1.0385 | 1.1269 | 319.9 |
| + post-hoc in-context cache | **1.7596** | **1.0383** | 1.0389 | **1.1258** | 321.9 |
| + `alpha-v2x16k-128m-rc16` | 1.7746 | 1.0392 | **1.0370** | 1.1271 | 333.1 |
| + post-hoc IC + `alpha-v2x16k-128m-rc16` | 1.7598 | 1.0383 | 1.0374 | 1.1260 | 330.6 |

### Canonical `knowledge-en-part-2` (`mixing.py models`, `evaluation.improvement`)

| Model | `stem_qa` | `nonstem_qa` | `gen_qa` | `math` | `code` | Paloma `text` | KE2 vs 16h `3B-f6` | KE2 vs 128h `w384l10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 16h `3B-f6` compact (4 vCPU, alone, ref) | 1.9394 | 1.7475 | 1.4713 | 1.0789 | 1.2079 | 1.3332 | +0.00% | -0.68% |
| 128h `w384l10` (`1,225M` tok, alone, ref) | 1.9819 | 1.7593 | 1.4330 | 1.0467 | 1.2086 | 1.3229 | - | +0.00% |
| **16h 8-vCPU `8B-f6` real-code (alone)** | **1.9483** | **1.7223** | **1.4313** | **1.0391** | **1.0385** | **1.3125** | **+2.92%** | **+2.26%** |
| **16h 8-vCPU `8B-f6` + `alpha_rc16` (alone)** | 1.9484 | **1.7221** | 1.4320 | 1.0392 | **1.0370** | **1.3123** | **+2.93%** | **+2.28%** |
| R2 16h `3B-f6` compact (+ own caches, ref) | 1.9311 | 1.7407 | 1.4478 | 1.0775 | 1.1997 | 1.3270 | +0.00% | -0.64% |
| 128h `w384l10` (+ own caches, ref) | 1.9706 | 1.7509 | 1.4176 | 1.0460 | 1.1993 | 1.3170 | - | +0.00% |
| **16h 8-vCPU `8B-f6` real-code (+ own caches)** | **1.9383** | **1.7157** | **1.4110** | **1.0387** | **1.0302** | **1.3076** | **+2.86%** | **+2.25%** |
| **16h 8-vCPU `8B-f6` + `alpha_rc16` (+ own caches)** | 1.9385 | **1.7155** | 1.4116 | 1.0388 | **1.0291** | **1.3076** | **+2.87%** | **+2.25%** |

Paloma domain breakdown for `scale-16h-8vcpu-rc16-count8b-f6-compact` plain: `web 1.3233` (`1.3194` own-cached), `encyclopedia 1.4563` (`1.4422`), `papers 1.1683` (`1.1516`), `posts 1.7536` (`1.7702`), `books 1.3471` (`1.3445`), and `news 1.5210` (`1.4816`).

### Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

| Configuration | `human_bpb` | `zlib_ratio` | `zlib_ratio` min to max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **16h 8-vCPU `8B-f6` (plain)** | **1.3007** | 1.0805 | **0.583** to 1.307 | 1.4012 | 1.0773 | 1.0098 | 0.05 | 121.2 | 4,336 MiB |
| 16h 8-vCPU `8B-f6` (+ `alpha_rc16`) | 1.3013 | 1.0753 | **0.583** to 1.318 | 1.4346 | 1.1021 | 1.0311 | 0.05 | 114.6 | 4,449 MiB |

Both runs reported `zero_prob_targets = 0`, `non_finite_steps = 0`, and `max_logprob_norm_err = 1e-6`. The `zlib_ratio_min = 0.583` occurred on 1 of 4 `web` prompts (`encyclopedia >= 1.011`, `papers >= 1.025`, `posts >= 0.958`, `books >= 1.064`, `news = 1.169`). Interactive `write.py` (`T=0.8`, 3 prompts, 160 tokens) ran at `139.1` to `155.2 tok/s` plain (`1,937` to `1,938 MiB` RSS) and `147.1` to `149.0 tok/s` with `+ alpha_rc16` (`1,937` to `1,938 MiB` RSS).

### Findings (8-vCPU 16-hour 8B flagship)

- **Beats the 128-hour `w384l10` baseline on all 6/6 canonical KE2 categories in 1/8 the wall time and 1/3 the training tokens.** At `16h` (`394.41M` tokens), `scale-16h-8vcpu-rc16-count8b-f6-compact` beat `whole-128h-r025-w384l10-v2x16k` (`1,225M` tokens) by **`+2.26%` alone** (`+2.25%` with own caches): `stem_qa -1.69%` (`-1.64%` cached), `nonstem_qa -2.10%` (`-2.01%`), `gen_qa -0.12%` (`-0.47%`), `math -0.72%` (`-0.70%`), `code -14.07%` (`-14.10%`), and Paloma `text -0.78%` (`-0.71%`). Against the 4-vCPU 16-hour `3B-f6` run (`182.93M` tokens), it gained **`+2.92%` alone** (`+2.86%` with own caches).
- **Alpha overlay saturates once the COUNT table reaches 8B real-code tokens.** With `2.087B` real-code `common-pile` tokens already indexed in `count-v2x16k-8b-f6-rc16-compact`, adding the `128 MiB` `alpha-v2x16k-128m-rc16` table (`80M` `common-pile` tokens) lowered `code_bpb` by `-0.14%` alone (`1.0385` to `1.0370`) and `-0.11%` own-cached (`1.0302` to `1.0291`), adding `+0.02%` alone and `+0.01%` own-cached on canonical KE2 (down from `-1.11%` `code_bpb` on top of 3B COUNT at 4 hours).
- **Memory headroom and next step.** Peak RSS during 16-hour training with the `6.2 GB` `mmap` COUNT table stayed at `11,460 MiB` (`52%` of `22 GiB` RAM, zero swap), leaving ample headroom for a matched-dollar 24-hour (`~$0.90`) official rematch against the 1-hour RTX 5090 baseline once the 4-hour GPU reverse-imports isolation A/B finishes.

## 8-vCPU 24-hour 8B real-code `compact-v2` flagship (`2026-12-17`)

On the same 8-vCPU `22 GiB` RAM AVX2 Linux host (`Intel Core Processor (Haswell, no TSX)`, `torch 2.9.1+cpu`), we ran the matched-dollar 24-hour (`~$0.92`) flagship (`scale-24h-8vcpu-rc16-count8b-f6-compact`) with the same `w384-l10` `hybrid-pairs` architecture and 8B `f=6` `compact-v2` real-code COUNT table (`count-v2x16k-8b-f6-rc16-compact`), enabling `--workers 4` (`--rate 0.25 --decay-over 24 --until 24 --eval-at 8 16 24 --average 0.998 --count-table-mmap --count-output --workers 4`).

### Training summary

- **Wall-clock progression**: `8h` (`14,292` steps, `234,160,128` tokens, peak RSS `13,164 MiB`), `16h` (`28,986` steps, `474,906,624` tokens, peak RSS `13,169 MiB`), **`24h` (`24.0001h`, `43,712` steps, `716,177,408` tokens, `~8,289 tok/s` average, peak RSS `13,207 MiB`, cgroup memory peak `10.5G`, `0 B` swap)**.
- **Learned gates at 24h**: `count_gates = [0.7355, 0.3572, 0.0277]`, `count_out_gate` `feat_mean_abs = 0.5747`, `hidden_mean_abs = 0.0640`, `bias = [4.1411, -1.6602, -1.6729, -0.8493, -0.1351, 0.0603, -0.0504]`.
- **Mix vs COUNT manifest note**: the training stream used 24 slots (including `news:1`), whereas `count-v2x16k-8b-f6-rc16-compact/manifest.json` indexed 23 slots across 9 sources (omitting `news`).

### `score.py` summary (`selection-05cd62cea5a690b1`, `context = 2048`)

| Eval configuration | `qa_bpb` | `math_bpb` | `code_bpb` | `val_bpb` | Wall time (s) |
|---|---:|---:|---:|---:|---:|
| Plain | 1.7520 | 1.0253 | **0.9994** | 1.1120 | 301.7 |
| + post-hoc in-context cache | **1.7417** | **1.0247** | 0.9998 | **1.1110** | 314.1 |
| + `alpha-v2x16k-128m-rc16` | 1.7523 | 1.0253 | 0.9988 | 1.1122 | 316.0 |
| + post-hoc IC + `alpha-v2x16k-128m-rc16` | 1.7419 | 1.0248 | 0.9993 | 1.1112 | 334.0 |

### Canonical `knowledge-en-part-2` (`mixing.py models`, selection and reserve)

| Split / Model | `qa_bpb` (`stem / nonstem / gen`) | `math` | `code` | Paloma `text` | KE2 vs `scale16h_8b` cached | KE2 alone vs `scale16h_8b` alone |
|---|---|---:|---:|---:|---:|---:|
| **Selection (`05cd62cea5a690b1`)** | | | | | | |
| `scale16h_8b` (cached, ref) | 1.7626 (1.9383 / 1.7157 / 1.4110) | 1.0387 | 1.0302 | 1.3076 | +0.00% | — |
| `scale16h_8b` (alone, ref) | 1.7745 (1.9483 / 1.7223 / 1.4313) | 1.0391 | 1.0385 | 1.3125 | -0.51% | +0.00% |
| **`scale24h_8b` (alone)** | **1.7520 (1.9242 / 1.7004 / 1.4155)** | **1.0253** | **0.9994** | **1.2950** | **+1.04%** | **+1.55%** |
| **`scale24h_8b` (cached)** | **1.7435 (1.9182 / 1.6958 / 1.3981)** | **1.0246** | **0.9934** | **1.2911** | **+1.44%** | — |
| `scale16h_8b + scale24h_8b` (cached) | 1.7307 (1.9023 / 1.6841 / 1.3892) | 1.0139 | 0.9853 | 1.2836 | +2.12% | — |
| **Reserve (`3932ab426d85aebc`)** | | | | | | |
| `scale16h_8b` (cached, ref) | 1.7719 (1.9339 / 1.7240 / 1.4235) | 1.0364 | 1.0437 | 1.3093 | +0.00% | — |
| `scale16h_8b` (alone, ref) | 1.7805 (1.9432 / 1.7263 / 1.4404) | 1.0371 | 1.0519 | 1.3146 | -0.47% | +0.00% |
| **`scale24h_8b` (alone)** | **1.7483 (1.9160 / 1.6920 / 1.4135)** | **1.0236** | **1.0118** | **1.2968** | **+1.25%** | **+1.72%** |
| **`scale24h_8b` (cached)** | **1.7429 (1.9090 / 1.6923 / 1.4014)** | **1.0227** | **1.0059** | **1.2926** | **+1.60%** | — |
| `scale16h_8b + scale24h_8b` (cached) | 1.7309 (1.8918 / 1.6818 / 1.3956) | 1.0119 | 0.9986 | 1.2851 | +2.25% | — |

Paloma domain breakdown for `scale24h_8b` plain (`alone` / `cached`):
- **Selection**: `web 1.3066 / 1.3032`, `encyclopedia 1.4340 / 1.4214`, `papers 1.1512 / 1.1363`, `posts 1.7249 / 1.7429`, `books 1.3221 / 1.3203`, `news 1.5086 / 1.4648`.
- **Reserve**: `web 1.3104 / 1.3062`, `encyclopedia 1.3727 / 1.3613`, `papers 1.1790 / 1.1626`, `posts 1.7371 / 1.7546`, `books 1.4476 / 1.4458`, `news 1.4726 / 1.4292`.

### Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

- `human_bpb 1.2868`, `zlib_ratio 1.0852` (`min 0.9281`, `max 1.2634` — zero repetition collapse across all 20 prompts, eliminating the 16h `web` `min 0.583` loop), `self_bpb 1.4618`, `self_vs_human_bpb 1.136`, `self_bpb_late_ratio 1.0358`, `eos_rate 0.15`, `110.0 tok/s`, peak RSS `4,312 MiB`, `zero_prob_targets = 0`, `non_finite_steps = 0`, `max_logprob_norm_err = 1e-6`.
- Interactive `write.py` (`T=0.8`, 3 prompts, 160 tokens): `140.7` to `148.7 tok/s`, `1,937 MiB` peak RSS.

### Findings (8-vCPU 24-hour 8B flagship)

- **Clean scaling across both selection and reserve.** Moving from 16h (`--workers 1`, `394.41M` tokens) to 24h (`--workers 4`, `716.18M` tokens, `+81.6%` tokens) gained **`+1.55%` alone / `+1.44%` cached on selection** and **`+1.72%` alone / `+1.60%` cached on reserve**, improving all 6/6 KE2 categories and pushing standalone `code_bpb` below `1.000` (`0.9994`) for the first time on CPU.
- **Confirms Alpha Code Memory saturation on 8B COUNT.** Adding `alpha-v2x16k-128m-rc16` lowered standalone `code_bpb` by only `-0.06%` (`0.9994` to `0.9988`) while slightly drifting `qa_bpb` and `val_bpb` (`+0.02%`), confirming its removal in Wave 1A.
- **Eliminates the 16h repetition outlier.** Closed-loop `zlib_ratio_min` improved from `0.583` at 16h to `0.9281` at 24h with zero non-finite or zero-probability steps.

### Zero-training diagnostics on the 24h flagship (`2026-12-17`)

Before launching the next training ablation, we ran three zero-training diagnostics on the 16h and 24h `8B` checkpoints (`selection-05cd62cea5a690b1`, `context = 2048`):

1. **`v2x16k` tokenizer compression & 8B COUNT manifest audit**:
   - Measured `bytes/tok` (`400` documents per source): `fineweb-edu 4.177`, `pes2o 4.010`, `wikipedia 3.529`, `finemath-4plus 3.254`, `common-pile 3.122`.
   - Per-shard `common-pile` (`100` documents per shard): Markdown shards (`0000/0005/0011/0017`) compressed at `3.306–3.455 bytes/tok`, whereas real code dropped sharply — Go (`0035`) `2.677`, C++ (`0023`) `2.733`, Python (`0077/0083`) `2.969 / 3.124`, PHP (`0065/0071`) `3.075 / 3.059`, JS (`0053/0059`) `3.198 / 3.189`, Java (`0041/0047`) `3.315 / 3.241`, Swift (`0089`) `3.518`, C# (`0029`) `3.597` (`25–36%` worse compression on core code languages than prose because `v2x16k` was trained on prose).
   - `count-v2x16k-8b-f6-rc16-compact/manifest.json` confirmed `8,000,000,000` tokens across `23` slots / `9` sources (`common-pile:6`, `fineweb-edu:6`, `finemath-4plus:3`, `infiwebmath-4plus:3`, and `1` each for `wikipedia`, `pes2o`, `stackexchange`, `project-gutenberg`, `cccc`), omitting `news` (`1/24` of training).
2. **4-choice QA accuracy (`score.py --rc`)**:
   - `scale16h_8b`: `0.3185` (`31.85%`, `528.8 s`) plain; **`0.3282`** (`32.82%`, `544.6 s`) with post-hoc `--in-context-cache`.
   - `scale24h_8b`: `0.3152` (`31.52%`, `520.5 s`) plain; **`0.3202`** (`32.02%`, `553.5 s`) with post-hoc `--in-context-cache`.
   - Post-hoc in-context cache consistently adds `+0.50` to `+0.97 pp` on 4-choice accuracy, while `24h` vs `16h` `qa_rc` stayed within noise (`-0.33 pp` plain / `-0.79 pp` `+IC`) despite `-1.27%` lower `qa_bpb`.
3. **Same-run `8h + 16h + 24h` checkpoint ensemble (`mixing.py models`)**:
   - Within `scale-24h-8vcpu-rc16-count8b-f6-compact`, mid-run un-decayed checkpoints lagged the decayed `24h` endpoint (`qa 1.7447`, `math 1.0247`, `code 0.9942`, `text 1.2913`) by `-4.91%` cached / `-5.86%` alone at `16h` (independent own-cache: `qa 1.7990`, `math 1.1032`, `code 1.0963`, `text 1.3428`) and `-8.42%` cached / `-10.20%` alone at `8h` (independent own-cache: `qa 1.8103`, `math 1.1726`, `code 1.1969`, `text 1.3843`).
   - Ensembling `h24 + h16 + h8` scored `qa 1.7384`, `math 1.0241`, `code 0.9946`, `text 1.2922` (**`+0.02%`** vs `h24` cached), showing that free same-run checkpoint ensembling under linear LR decay does not match ensembling two independently decayed runs (`scale16h_8b + scale24h_8b`, `+0.68%` over `scale24h_8b`).

## 16-vCPU 24-hour Step 3 mix rebalancing & pure-code 8B COUNT (`2026-12-18` — mix rejected)

Run on a 16-vCPU `30 GiB` RAM Linux host (`AMD EPYC-Rome`, commit `51118a4`) to test a rebalanced 24-slot 10-source corpus mix paired with a 100% pure-code `common-pile` (`Markdown = 0`) and a matched 10-source 8B `compact-v2` COUNT table, executed via the new shared-memory multi-process spread (`--processes 8`, `OMP=16`; see [update-speed.md](update-speed.md)).

### Setup and build summary

- **Architecture and schedule**: `hybrid-pairs` `w384-l10`, `mlp_hidden = 192`, `v2x16k`, `--rate 0.25 --decay-over 24 --until 24 --eval-at 8 16 24 --average 0.998 --count-table-mmap --count-output --processes 8` (`OMP=16`).
- **Pure-code `common-pile`**: 16 shards (`stack-edu-0018` through `stack-edu-0090`, excluding Markdown shards `0000..0017` per `d24d6b7`), audited across 200 sampled documents per shard (`Markdown = 0` in all 16 shards).
- **Matched 10-source 8B `compact-v2` COUNT table (`count-v2x16k-8b-f6-step3-compact`)**: `8,000,000,000` tokens (`common-pile 1.333B`, `finemath-4plus 666.7M`, `infiwebmath-4plus 666.7M`, `wikipedia 666.7M`, `pes2o 1.000B`, `stackexchange 666.7M`, `project-gutenberg 333.3M`, `cccc 666.7M`, `news 45.2M`, and `fineweb-edu 1.955B` via `--fill-from-last`), `392,266,236` rows (`16,366` / `19,517,292` / `105,094,695` / `146,140,065` / `121,497,818` for orders `1..5`), `6,259,967,551` bytes (`6,260.0 MB`), built in `5,049.5 s` (`2,896.5 s` tokenization + `2,153.0 s` counting).
- **Step 3 24-slot training mix**: `fineweb-edu:5, common-pile:4, finemath-4plus:2, infiwebmath-4plus:2, pes2o:3, wikipedia:2, stackexchange:2, cccc:2, project-gutenberg:1, news:1` (`math + code = 8/24 = 33.3%`, reduced from `12/24 = 50%` in the 8-vCPU 24h baseline).
- **Training progression (`scale-24h-16vcpu-step3-mix-count8b`)**: `8h` (`23,266` steps, `381.19M` tokens, parent peak RSS `5,085 MiB`), `16h` (`46,571` steps, `763.02M` tokens, `5,091 MiB`), **`24h` (`68,795` steps, `1,127,137,280` tokens = `1.127B`, `13,046 tok/s` avg, `+57.4%` vs `scale24h_base` `716.18M` tokens, parent peak RSS `5,091 MiB`, `0` swap growth)**.
- **Learned gates at 24h**: `count_gates = [0.6760, 0.4115, 0.0444]`, `count_out_gate` `feat_mean_abs = 0.6516`, `hidden_mean_abs = 0.0714`, `bias = [4.0187, -2.3729, -1.6995, -0.6837, -0.0343, 0.1540, 0.1217]`.

### `score.py` summary (`selection-05cd62cea5a690b1`, `context = 2048`)

| Eval configuration | `qa_bpb` | `math_bpb` | `code_bpb` | `val_bpb` | `qa_rc` (4-choice) | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 1.7444 | 1.0512 | 1.0143 | 1.1353 | **34.40%** (`0.3440`) | 479.0 (`rc`: 861.8) |
| + post-hoc IC (`max_weight = 0.45`) | 1.7338 | 1.0503 | 1.0148 | 1.1339 | **34.45%** (`0.3445`) | 542.7 (`rc`: 870.4) |

4-choice `qa_rc` jumped `+2.88 pp` plain / `+2.43 pp` `+IC` over `scale24h_base` (`31.52% / 32.02%`) and `+1.39 pp` plain / `+1.24 pp` `+IC` even over `mlp384_24h` (`33.01% / 33.21%`, [model-size.md](model-size.md)).

### Canonical `knowledge-en-part-2` (`mixing.py models`, independent own-cache and alone)

Exact `evaluation.improvement()` compared against the 8-vCPU 24h baseline (`scale24h_base`, `mlp_hidden = 192`, `716.18M` tokens, original 24-slot mix) and the 8-vCPU 24h flagship (`mlp384_24h`, `591.43M` tokens, [model-size.md](model-size.md)):

| Split / Model | `qa_bpb` (`stem / nonstem / gen`) | `math` | `code` | Paloma `text` | KE2 vs `scale24h_base` (same mode) | KE2 vs `mlp384_24h` (same mode) |
|---|---|---:|---:|---:|---:|---:|
| **Selection (`05cd62cea5a690b1`)** | | | | | | |
| `scale24h_base` (alone, ref) | 1.7520 (1.9242 / 1.7004 / 1.4155) | 1.0253 | 0.9994 | 1.2950 | base | -0.87% |
| `mlp384_24h` (alone, ref) | 1.7292 (1.8899 / 1.6872 / 1.3961) | 1.0136 | 0.9926 | 1.2875 | +0.87% | base |
| `step3_24h` (alone) | 1.7444 (1.9023 / 1.6930 / 1.4426) | 1.0512 | 1.0143 | 1.2988 | **-0.58%** | **-1.46%** |
| `scale24h_base` (own-cached, ref) | 1.7435 (1.9182 / 1.6958 / 1.3981) | 1.0246 | 0.9934 | 1.2911 | base | -0.82% |
| `step3_24h` (own-cached) | 1.7382 (1.8996 / 1.6921 / 1.4200) | 1.0499 | 1.0073 | 1.2936 | **-0.52%** | **-1.33%** |
| **Reserve (`3932ab426d85aebc`)** | | | | | | |
| `scale24h_base` (alone, ref) | 1.7483 (1.9160 / 1.6920 / 1.4135) | 1.0236 | 1.0118 | 1.2968 | base | -0.94% |
| `mlp384_24h` (alone, ref) | 1.7203 (1.8741 / 1.6735 / 1.3990) | 1.0108 | 1.0031 | 1.2890 | +0.94% | base |
| `step3_24h` (alone) | 1.7286 (1.8757 / 1.6818 / 1.4264) | 1.0474 | 1.0165 | 1.3004 | **-0.24%** | **-1.19%** |
| `scale24h_base` (own-cached, ref) | 1.7429 (1.9090 / 1.6923 / 1.4014) | 1.0227 | 1.0059 | 1.2926 | base | -0.88% |
| `step3_24h` (own-cached) | 1.7240 (1.8712 / 1.6847 / 1.4067) | 1.0463 | 1.0106 | 1.2949 | **-0.16%** | **-1.02%** |

Paloma domain breakdown for `step3_24h` (`alone / own-cached`):
- **Selection**: `web 1.3367 / 1.3295`, `encyclopedia 1.4179 / 1.4034`, `papers 1.1283 / 1.1149`, `posts 1.7553 / 1.7698`, `books 1.3217 / 1.3194`, `news 1.4994 / 1.4662`.
- **Reserve**: `web 1.3401 / 1.3320`, `encyclopedia 1.3552 / 1.3423`, `papers 1.1633 / 1.1485`, `posts 1.7673 / 1.7815`, `books 1.4480 / 1.4457`, `news 1.4661 / 1.4335`.

Per-category alone BPB deltas vs `scale24h_base` (`selection / reserve`, negative is better):
- **Improved**: `stem_qa` (`-1.14% / -2.11%`), `nonstem_qa` (`-0.43% / -0.60%`), `papers` (`-1.99% / -1.33%`), `encyclopedia` (`-1.12% / -1.27%`), `news` (`-0.61% / -0.44%`), `books` (`-0.03% / +0.03%`, flat).
- **Regressed**: `math` (`+2.52% / +2.32%`), `web` (`+2.31% / +2.26%`), `posts` (`+1.76% / +1.74%`), `gen_qa` (`+1.91% / +0.92%`), `code` (`+1.49% / +0.47%`).

### Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

- `human_bpb 1.2965` (worse than `1.2868` base and `1.2800` `mlp384_24h`), `zlib_ratio 1.0876`, `zlib_ratio_min 0.8807` (`max 1.2442`, zero repetition loops, down from `0.9281` base / `0.9531` `mlp384_24h`), `self_bpb 1.2845`, `self_vs_human_bpb 0.9907`, `self_bpb_late_ratio 0.9922`, `eos_rate 0.10`, `65.6 tok/s`, peak RSS `4,364 MiB`, `zero_prob_targets = 0`, `non_finite_steps = 0`, `max_logprob_norm_err = 9.02e-7`.

### Findings and verdict

- **Step 3 24-slot mix rebalancing is REJECTED.** Even with `+57.4%` more training tokens (`1.127B` vs `716.18M`), cutting `math` (`6 -> 4`), `code` (`6 -> 4`), and `fineweb-edu` (`6 -> 5`) tripped the pre-registered `> 1–2%` regression guardrail (`math +2.52% / +2.32%`, `web +2.31% / +2.26%`, `code +1.49% / +0.47%`) and regressed overall canonical KE2 (`-0.58%` selection / `-0.24%` reserve alone) as well as closed-loop `generation_check` (`human_bpb 1.2965`, `zlib_ratio_min 0.8807`). Under KE2's weights (`text` = 50%, `math` = 10%, `code` = 10%), shrinking `fineweb-edu`, `math`, and `code` cannot be offset by boosting `pes2o`, `wikipedia`, `stackexchange`, and `cccc`.
- **Two separately validated positives**: (1) `--processes 8` (`OMP=16`) ran cleanly for 24 hours at `13,046 tok/s` (`1.127B` tokens, `0` swap growth, `5,091 MiB` parent RSS), and (2) heavier `pes2o`/`wikipedia` coverage combined with token scale drove a sharp 4-choice `qa_rc` jump to `34.45%` (`+2.43 pp` vs base, `+1.24 pp` vs `mlp384_24h`) alongside strong `stem_qa`/`papers`/`encyclopedia` gains.
- **Next step**: preserve the original winning 24-slot balance (`fineweb-edu:6, common-pile:6 [pure code], finemath-4plus:3, infiwebmath-4plus:3, 1 each of wikipedia/pes2o/stackexchange/project-gutenberg/cccc/news`) with a matched 9-source 23-slot pure-code 8B `compact-v2` COUNT table for the next 16-vCPU flagship run once the `mlp_hidden = 768` control completes.
