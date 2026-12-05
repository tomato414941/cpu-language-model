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
