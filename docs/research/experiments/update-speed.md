# The speed of an update

How fast does the line's model learn on a CPU, where does an update's time go, and what do more processors add?

## One run alone

Measured on 2026-11-28 on the 8-vCPU server (AMD EPYC of the Zen 2 generation) with nothing else running. hybrid-pairs as `learn.py` has it at 75fa6c5, at width 384 with 8 layers and v2x16k, learned from the line's mixture with the recipe's updates: four microbatches of 4 rows of 1,024 tokens. Each figure is the mean of 6 to 8 updates after two that are not counted. The same setting measured twice differed by 3% to 6%.

| processors | tokens a second | for each processor |
|---|---|---|
| 1 | 1,361 | 1,361 |
| 2 | 2,327 | 1,164 |
| 4 | 3,113 | 778 |
| 8 | 4,885 | 611 |

- Three runs at once on two processors each read 2,131 to 2,271 tokens a second, 6,605 together.
- On two processors the backward pass takes 62% of an update's time, the forward pass 32%, the optimizers 5% and reading the data under 1%. By operation, matrix products take 47% and attention 20%. Elementwise operations take most of the rest.
- By the model's own count of 4.2e7 FLOPs a token, training on two processors does 98 GFLOP/s. The product of two matrices of 1,024 by 1,024 did 118 to 182 GFLOP/s on the same two processors.
- On a 4-vCPU OVHcloud VPS with 7.75 GB of memory, on 2026-11-25, the model as it was then read 3,171 tokens a second on four processors and 1,820 on two. Of two runs at once on two processors each, one was killed. Each run held 4.0 to 4.1 GB.

## One larger microbatch

The same tokens an update in one microbatch of 16 rows, or two of 8. For the timing, a microbatch's rows came from one source. A run would put the four sources' rows together.

| processors | four of 4 rows | one of 16 rows |
|---|---|---|
| 2 | 2,327 | 2,450 |
| 4 | 3,113 | 3,279 |
| 8 | 4,885 | 6,482 |

One microbatch of 16 rows peaked at 6.8 GB of memory, where a run with four of 4 peaks at 4.4 GB. Two of 8 rows read 5,792 tokens a second on 8 processors and peaked at 5.7 GB.

## torch.compile

The compiled model gives the same loss, and the same gradients to within 3e-5 of each weight's largest, apart from one scalar whose gradient is near zero.

| setting | not compiled | compiled |
|---|---|---|
| 2 processors | 2,327 | 2,298 |
| 8 processors | 4,885 | 3,330 |
| three runs at once, 2 processors each | 2,131 to 2,271 | 2,136 to 2,641 |

## An update's microbatches at once

Measured on 2026-11-29 on the same server with nothing else running. An update's four microbatches do not depend on each other, so `learn.py --workers` learns each on a thread of its own and leaves the sum of their gradients to the optimizers, whose step uses every processor. The threads share the run's processors. Each figure is from three minutes of `learn.py` at steady rates, without the first four updates, with the run's peak memory.

| processors | one thread of updates | `--workers 2` | `--workers 4` |
|---|---|---|---|
| 2 | 2,300 (4.4 GB) | 2,413 (5.3 GB) | |
| 4 | 3,170 (4.4 GB) | 3,617 (5.2 GB) | 4,562 (7.4 GB) |
| 8 | 4,897 (4.4 GB) | | 6,430 (7.4 GB) |

- On one processor, twelve updates with `--workers 4` gave the same losses as with one thread, to every digit logged.
- Separate runs at once show what the processors can do: four on two processors each read 8,651 tokens a second together, and four on one processor each 5,200. The threads reach 74% and 88% of that.
- In a timing of the updates alone, eight threads on eight microbatches of 2 rows read 7,000 to 7,200 tokens a second on 8 processors. `learn.py` keeps the recipe's four microbatches.
- With the optimizers' step on one processor, the step took 24% of an update's time, and on all eight 7%.

## A 16-hour run alone on the server

Run on 2026-11-29 on the same server: one run on all 8 processors with `--workers 4`, with `learn.py` as 7c0abe3 has it. It follows the plan of the 16-hour run without changes in [the order of the data](autoresearch-findings.md#the-order-of-the-data), which learned the same model on two processors beside two other runs. Gains are the evaluation's over that run ([terms](../README.md#terms)).

| run | tokens | peak memory | with the caches | model alone | the form that writes |
|---|---|---|---|---|---|
| two processors | 134M | 4.5 GB | base | base | base |
| 8 processors, `--workers 4` | 366M | 7.5 GB | +3.12% | +3.28% | +2.67% |

- On the reserve, in the same three columns, it gains +3.15%, +3.33% and +2.68%.
- The model alone is better in every category, most in code (+6.3%), math (+4.5%) and books (+4.4%), and least in stem_qa (+0.7%) and nonstem_qa (+1.5%). In the form that writes, it loses 0.6% in stem_qa.
- It read 2.74 times the tokens on four times the processors. For the model alone, the gain is 2.3% for each doubling of the tokens. At this width, 32 hours gained 2.24% on 16 hours with the model as it was then ([training-length](training-length.md)).
- Over the 16 hours it read 6,352 tokens a second, 1.2% under the three-minute figure above. Between 3.4 and 4.3 hours into the run, other work ran on the server, this project's tests among it. Five of the 111 logged windows fall there and read 3,811 to 5,927 tokens a second. The other windows read 6,195 to 6,498.

## Findings

- On two processors, training runs at half to four fifths of the speed of a plain matrix product. No large factor is left in the arithmetic itself.
- Processors beyond two add less. A run on 8 reads 2.1 times what it reads on 2, so runs of two processors each use a machine best, as the experiments do.
- A run alone on a machine reads 1.44 times as much on 4 processors, and 1.31 times as much on 8, when its four microbatches are learned at once on threads (`--workers 4`). The gradients are the same, and it takes 3 GB more memory. On 2 processors two threads read 5% more, which is within what two measurements differ by.
- In 16 hours alone on the server's 8 processors with `--workers 4`, a run reads 2.74 times the tokens of a run on two processors and gains 3.1% to 3.3% over it (2.7% in the form that writes). That is 2.3% for each doubling of the tokens, about what learning twice as long gained at this width.
- For one run on 8 processors, one microbatch of 16 rows reads a third more than four of 4, for 2.4 GB more memory. On 2 or 4 processors it reads 5% more, which is within what two measurements differ by.
- torch.compile shows no gain that these short measurements can tell from their own scatter, and reads a third less on 8 processors. The line does not use it.

## Shared-memory multi-process microbatch spread on 16 vCPU (2026-12-17 to 2026-12-18)

Measured on a 16-vCPU `30 GiB` RAM Linux server (`AMD EPYC-Rome`) with `hybrid-pairs` `w384-l10` (`mlp_hidden = 192`), `v2x16k`, a real `6.26 GB` mmap 8B `compact-v2` COUNT table (`count-v2x16k-8b-f6-step3-compact`), and `--count-output`. Single-process threaded `--workers 4` plateaus around 8 threads on 16 cores due to Python/autograd thread contention and cross-CCX OpenMP overhead, so commit `51118a4` added shared-memory multi-process microbatch spread (`process_spread.py`, `learn.py --processes`).

### Real-8B-COUNT steady-state benchmark

| configuration | mean `tok/s` | median `tok/s` | vs `single_mlp192_8t` | parent peak RSS | system peak used RAM | `/dev/shm` peak | `step40_loss` (`step60`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `single_mlp192_8t` (`--workers 4`, `OMP=8`) | 7,854.3 | 7,876.5 | 1.000x | 13,005 MiB | — | — | 4.4424 |
| `single_mlp384_8t` (`--workers 4`, `OMP=8`) | 6,563.2 | 6,525.0 | 0.836x | 13,426 MiB | — | — | — |
| `dual_mlp192` (`2x` 8-core `--workers 4`, `taskset 0-7` / `8-15`) | 11,234.5 (`5,612.8 + 5,621.8`) | — | 1.430x | 13,003 / 12,991 MiB | — | — | — |
| `--processes 4` (`OMP=8`) | 10,006.4 | 9,821.0 | 1.274x | 4,241 MiB | 11,287 MiB | 1,384 MiB | 4.4423 |
| `--processes 8` (`OMP=8`) | 11,005.0 | 10,973.0 | 1.401x | 4,986 MiB | 12,966 MiB | 2,141 MiB | 4.4423 |
| `--processes 16` (`OMP=8`) | 11,014.4 | 10,688.0 | 1.402x | 7,710 MiB | 16,348 MiB | 3,654 MiB | 4.4423 |
| `--processes 16` (`OMP=16`) | 11,661.1 | 11,937.0 | 1.485x | 7,710 MiB | 16,318 MiB | 3,654 MiB | 4.4423 (4.2690) |
| **`--processes 8` (`OMP=16`, winner)** | **12,111.7** | **12,307.5** | **1.542x** | **4,995 MiB** | **12,942 MiB** | **2,141 MiB** | **4.4423 (4.2690)** |

- Every `--processes` sweep recorded `0` swap growth (`10 MiB` pre-existing system swap throughout) and matched `single_mlp192_8t` loss (`4.4423` vs `4.4424` at step 40; `4.2690` at step 60 across `P=8` and `P=16`).
- `--processes 8` with `OMP=16` beat `--processes 16` by `+451 tok/s` while using `3.4 GiB` less system RAM, and beat running two independent 8-core processes (`11,234.5 tok/s` aggregate) on a single model.

### 24-hour sustained validation

In a full 24-hour run (`scale-24h-16vcpu-step3-mix-count8b`, `--processes 8`, `OMP=16`, `MemoryMax=26G`), throughput sustained above the short benchmark with zero worker or `/dev/shm` leaks and zero swap growth:

- `8.0h`: `23,266` steps, `381,190,144` tokens (`381.19M`), parent peak RSS `5,085 MiB`.
- `16.0h`: `46,571` steps, `763,019,264` tokens (`763.02M`), parent peak RSS `5,091 MiB`.
- **`24.0h`**: **`68,795` steps, `1,127,137,280` tokens (`1.127B`), `13,046 tok/s` sustained average** (`+57.4%` tokens vs the 8-vCPU 24-hour `--workers 4` run's `716.18M` tokens), parent peak RSS `5,091 MiB`, `0` swap growth.

### Per-phase micro-profile and parent-overhead screening (2026-12-19)

To test whether parent-side sparse gradient IPC, optimizer work, or synchronous microbatch loading held meaningful lossless speedup on `--processes 8` (`OMP=16`), we profiled 30 steps (`10` warmup, `20` steady-state) on the same 16-vCPU `AMD EPYC-Rome` server with `w384-l10`, `--mlp-hidden 384`, a real 8B `compact-v2` mmap COUNT table, and `fineweb-edu`:

- Steady-state mean step: `1,321.7 ms` (`12,396.2 tok/s`, median `1,268.0 ms`), parent peak RSS `5,111.8 MiB`, sparse `pairs` gradients coalesced from `52,659` raw entries to `45,488` unique rows per step.

| phase | mean (`ms`) | share of step | notes |
|---|---:|---:|---|
| `worker_wait` | 1,059.9 | 80.19% | worker `min 987.0 / med 1,027.1 / max 1,059.8 ms` (spread `72.8 ms` / `5.51%`) |
| `opt_muon` | 132.3 | 10.01% | 8 groups / 60 matrices = `68.78 GFLOPs` (~`520 GFLOP/s` effective in-loop) |
| `data_load` | 52.3 | 3.96% | median `7.2 ms`, p95 `204.3 ms` on single-source `fineweb-edu` |
| `dense_reduce` | 29.3 | 2.22% | ~`56.6 GB/s` aggregate RAM bandwidth across 8 shared gradient buffers |
| `opt_sparse_adam` | 15.6 | 1.18% | parent `SparseAdam` step on `pairs.weight` |
| `opt_adamw` | 12.5 | 0.95% | scalar/embedding/head AdamW step |
| `sparse_coalesce` | 11.4 | 0.86% | parent-side dedup/sum of 8 worker sparse buffers |
| `ema_lerp` | 7.1 | 0.54% | EMA weight update |
| `zero_grad` | 0.7 | 0.05% | gradient buffer reset |
| `shm_prep` | 0.4 | 0.03% | batch copy into `/dev/shm` |

Every parent-side lossless optimization candidate was screened against a `>= 3.0%` wall-time speedup gate and **rejected**:

1. **Custom C/OpenMP sparse IPC + `SparseAdam` kernel**: `sparse_coalesce + opt_sparse_adam` totals only `27.0 ms` (`2.04%` of step time). The earlier `+11.40%` speedup observed in the rejected `--pair-scale 4` (`flat4x`) A/B came from worker forward/backward work (`pair_dim 96 -> 24`), not from parent sparse IPC.
2. **Thread-pooled Muon orthogonalization**: Standalone benchmarks confirmed MKL 16-thread GEMMs already saturate host FMA throughput (`164-193 ms` standalone / `132.3 ms` in-loop vs `276 ms` at 8t and `1,052 ms` at 1t). Dispatching the 8 groups across a `ThreadPoolExecutor` with `MKL_Set_Num_Threads_Local(1)` was slower (`180-203 ms`), and PyTorch's bundled `libtorch_cpu.so` does not export `cblas_ssyrk`.
3. **Dense gradient reduction**: `29.3 ms` (`2.22%`) is already near the host memory-bandwidth ceiling (`56.6 GB/s`).
4. **1-thread async microbatch prefetching on the real 23-slot gzip mixture**: Tested via an alternating 4-round A/B (`SYNC, PREFETCH, SYNC, PREFETCH`; 25 steps + 5 warmup per round; real 9-source 23-slot mixture + 8B `compact-v2` COUNT). Loss matched bit-for-bit (`max_loss_diff = 0.0`) and stream `consumed` counts matched identically across all 9 sources. Prefetching cut synchronous `data_load` wait from `35.1 / 33.7 ms` (`2.6%-2.7%` of step) to `2.4 / 2.2 ms`, yet overall step throughput changed by `+1.35%` in Pair 1 (`12,616.6 -> 12,786.3 tok/s`) and `-8.73%` in Pair 2 (`12,714.2 -> 11,603.7 tok/s`; mean `-3.71%`) because the background reader thread contended with the 8 active worker processes for CPU and memory bandwidth. Rejected; `learn.py` remains synchronous.
