# CPU data curation and late-stage educational curriculum (`--curate basic --final-mix`)

Run on 2026-12-06. Does combining per-document CPU quality filtering plus Bloom deduplication (`--curate basic`) with a two-phase late-stage mix shift (`--final-mix-share 0.2`, replacing `project-gutenberg`, `news`, and `cccc` with `wikipedia`, `pes2o`, and `stackexchange` for the final 20% of training) improve on the 4-hour Track A native 200M COUNT baseline on the same 4-vCPU server?

## Setup

Both arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part ten-source Phase 0 mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server and native binary (commit `19cc00a`). The candidate added `--curate basic --final-mix-share 0.2` with `--final-mix` keeping 6 parts `fineweb-edu`, 6 parts `common-pile`, 6 parts math (`finemath-4plus`/`infiwebmath-4plus`), and shifting the remaining 6 parts from 1 part each of `wikipedia`, `pes2o`, `stackexchange`, `project-gutenberg`, `news`, `cccc` to 2 parts each of `wikipedia`, `pes2o`, `stackexchange` (`runs/ab-4h-count-curate-anneal-w384l10-v2x16k/points/00004.001h`, scored on `selection-05cd62cea5a690b1` with context length 2048).

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | Native 200M COUNT (4h) | + `--curate basic` & 20% `--final-mix` (4h) | Delta | Native + Post-hoc IC | Candidate + Post-hoc IC |
|---|---:|---:|---:|---:|---:|
| `qa_bpb` | **1.9692** | 1.9784 | +0.47% (worse) | 1.9534 | **1.9532** (-0.01%) |
| `math_bpb` | **1.2237** | 1.2381 | +1.18% (worse) | **1.2224** | 1.2345 (+0.99%) |
| `code_bpb` | **1.4929** | 1.5075 | +0.98% (worse) | **1.4944** | 1.5081 (+0.92%) |
| `val_bpb` | **1.2917** | 1.3015 | +0.76% (worse) | **1.2884** | 1.2977 (+0.72%) |
| Training tokens (4h) | 42.35M (step 2,585) | 38.50M (step 2,350) | -9.09% | — | — |
| Eval wall time (s) | 653.1 | 646.1 | -1.1% | 649.8 | 626.9 |
| Train peak RSS (MB) | 5,147 | 5,148 | +1 MB | — | — |
| Write peak RSS (MB) | 1,447 | 1,447 | 0 MB | — | — |

## Findings

- Not adopted as a 4-hour baseline change. The `mix_switch` event fired cleanly at `step 1,854` (`3.2013h`) with zero RAM increase (+1 MB), and `write.py` generation at temperature `0.8` stayed coherent at `44.4–57.5 tok/s` (`1,447 MB` RSS), but all four plain suites regressed (`+0.47%` to `+1.18%`) and three of four suites regressed with post-hoc `--in-context-cache` (`qa_bpb` tied at `1.9532` vs `1.9534`).
- Throughput confounder accounted for: throughput dipped to `2,368–2,596 tok/s` during hours `0.0–1.5` due to shared-host contention, then recovered to `2,818–2,920 tok/s` during hours `2.16–3.19` (while both `--curate basic` and the Phase 0 mix were still active) and `2,802–2,885 tok/s` after `mix_switch`, leaving steady-state curation overhead around `1–2%` and total tokens `-9.09%` lower (`38.50M` vs `42.35M`).
- Per-token check against the pure token-scaling curve between PyTorch 200M COUNT (`36.01M`: `1.9652 / 1.2498 / 1.5301 / 1.3078`) and Native 200M COUNT (`42.35M`: `1.9692 / 1.2237 / 1.4929 / 1.2917`): linearly interpolating at `38.50M` predicts `math 1.2395`, `code 1.5155`, `val 1.3015`, and `qa ~1.967`. The candidate matches the interpolated scaling curve on `val` (`1.3015`, `0.00%`) and `math` (`1.2381`, `-0.11%`), is slightly ahead on `code` (`-0.53%`), and slightly behind on `qa` (`+0.58%`). Thus, even controlling for the host-induced token deficit, this mild setting did not deliver a clear per-token improvement.
- Why the effect was near-null: (1) the ten overlap-excluded sources are already clean under `basic` (`fineweb-edu` kept `99.99%` of `16,642` docs, `wikipedia` `99.94%`, `stackexchange` `99.89%`, `common-pile` `99.55%`; the largest drops were `finemath-4plus` at `97.18%` and `infiwebmath-4plus` at `98.02%`, predominantly from `repeated_ngrams` which may filter structured multi-part math proofs); (2) `--final-mix` shifted only `3/24 = 12.5%` of sources during the final `20%` of training (`2.5%` of total token exposure).
- Track A native 200M COUNT (`1.9692 / 1.2237 / 1.4929 / 1.2917`) remains the adopted 4-hour baseline for the next controlled paired A/B: decoupled `--count-output` (commit `353c6de`).
