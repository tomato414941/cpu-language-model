# Native AVX2/OpenMP CPU kernels and grouped HierarchicalHead

Run on 2026-12-06. Does replacing the model's hottest non-GEMM ops (`GatedState`, `DynamicTanh`, `local_mix`, `mix_previous`, `scalar_prelu`) with AVX2+FMA+OpenMP C kernels (`native/ops.c`) and grouping `HierarchicalHead`'s active tail slices into a single-pass loss (`gpt.py`, commits `99b66c6` / `19cc00a`) speed up 4-hour training and evaluation without changing the math, and how much BPB do the extra training tokens yield?

## Setup

Both training arms used `hybrid-pairs`, width 384, 10 layers, `v2x16k`, the 200M COUNT table (`count-v2x16k-200m`), the same 24-part ten-source mix, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998`, on the same 4-vCPU server, scored on `selection-05cd62cea5a690b1` (`knowledge-en-part-2`) with context length 2048. Numerically, native vs PyTorch 1-step training loss diff on `w384-l10` is `0.00e+00`, max parameter gradient diff is `4.60e-09`, and eval logprob max diff is `1.91e-06`.

## Results

The measure is bits per UTF-8 byte (lower is better).

| Metric | PyTorch 200M COUNT (4h) | Native 200M COUNT (4h) | Delta (Native vs PyTorch) | Native + Post-hoc IC |
|---|---:|---:|---:|---:|
| `qa_bpb` | 1.9652 | 1.9692 | +0.20% (flat/noise) | 1.9534 (-0.80% vs native) |
| `math_bpb` | 1.2498 | 1.2237 | -2.09% (better) | 1.2224 |
| `code_bpb` | 1.5301 | 1.4929 | -2.43% (better) | 1.4944 |
| `val_bpb` | 1.3078 | 1.2917 | -1.23% (better) | 1.2884 |
| Training tokens (4h) | 36.01M (step 2,198) | 42.35M (step 2,585) | +17.6% | — |
| Eval wall time (s) | 867.2 | 653.1 | -24.7% (1.33x faster) | 649.8 |
| Train peak RSS (MB) | 5,704 | 5,147 | -557 MB | — |
| Write peak RSS (MB) | 2,041 | 1,447 | -594 MB (with mmap) | — |
| Cached `write.py` (tok/s) | 50.97 | 56.60 | +11.0% | — |

## Findings

- Adopted as the new 4-hour baseline. With zero mathematical change, the native CPU kernels delivered +17.6% more real end-to-end training tokens in 4 hours (42.35M vs 36.01M), cut training peak RSS by 557 MB (5,147 MB vs 5,704 MB), sped up evaluation by 1.33x (653.1s vs 867.2s), and improved `math_bpb` (-2.09%), `code_bpb` (-2.43%), and `val_bpb` (-1.23%), while `qa_bpb` stayed within the ~0.2% single-run variance (+0.20%).
- Stacking writing-safe post-hoc `--in-context-cache` (`score.py --in-context-cache`) on the native baseline again improved `qa_bpb` (1.9692 -> 1.9534, -0.80%), `math_bpb` (1.2237 -> 1.2224), and `val_bpb` (1.2917 -> 1.2884) at 0 extra training time or RAM.
- Next controlled paired A/B on this exact Track A binary: adding `--count-output` (output-side COUNT probability mixture) with all other flags identical.

## Round 2: Tiled attention, fused norms, sparse spelling, and single-token generation (2026-12-07)

Post-Round-1 CPU profiling on the production winning stack (`hybrid-pairs` w384-l10 + 200M COUNT + decoupled `--count-output`) identified the remaining non-GEMM bottlenecks:
- Training (`[4, 1024]` fwd+bwd): SDPA recomputed backward (18.8%), unfused norms / RoPE+RMSNorm / SwiGLU+RMSNorm / `residual_mix` (~16%), and full-16k `spelling` `EmbeddingBag` (~2%).
- Cached generation (`write_steps` 128+128): full-16k `spelling` `EmbeddingBag` (37.0%), `HierarchicalHead` 32-group full-vocab loop (22.8%, also run needlessly during prompt prefill), `O(T^2)` KV-cache `torch.cat` (11.9%), and full-sequence `CountTable` probing (7.2%).

Round 2 adds portable AVX2+FMA+OpenMP C kernels (`native/ops.c`, `native/count_lookup.c`) and Python wiring (`native.py`, `gpt.py`, `count_table.py`, `write.py`) with zero mathematical or checkpoint-format change:
- Block-tiled causal/banded attention (`_TiledAttentionFn`, `blk=128`, portable `torch.bmm`/`baddbmm_` + `attn_masked_softmax_inplace_f32` / `attn_softmax_bwd_inplace_f32`, saving strip probabilities capped at 64 MB/layer to avoid backward `Q@K^T` and `exp` recomputation).
- Fused AVX2+FMA+OpenMP `rms_norm`, `rope_rms_norm`, `swiglu_rms_norm`, and `residual_mix` (forward + backward, FP64 reductions).
- Single-token `hierarchical_full_logprobs_f32`, sparse unique-only `GPT._spelling_embed`, dynamic-growth zero-cat KV cache in `CausalSelfAttention.step`, `CountTable.candidates(..., last=True)`, and `GPT.step(..., logits=False)` / `Reader.next(..., need_logits=False)` skipping the output head during prompt prefill.

### Setup & parity

Measured on an idle 2-vCPU x86-64-v3 (Haswell, AVX2+FMA) CPU host using real Paloma validation text tokens (`v2x16k`) and the trained 4h `hybrid-pairs` w384-l10 + 200M COUNT + decoupled `--count-output` checkpoint (`00004.001h`), with 5 alternating subprocess rounds (`BASE, R2, BASE, R2, ...`) comparing Round 1 (`c2606cf`) vs Round 2.

- 1-microbatch training loss diff: `9.54e-07` (4x[4,1024] step loss diff `0.00e+00`)
- Max parameter gradient diff (173 params): `2.38e-07`
- Eval per-token NLL max diff: `1.14e-05` (mean NLL diff `0.00e+00`)
- Cached `write_steps`: `64/64` (parity) and `128/128` (all 5 benchmark rounds) exact token match, max logprob diff `7.53e-07`
- Full test suite: 479 passed, 2 skipped

### Interleaved A/B results (n = 5 alternating rounds per side)

| Workload | Round 1 median (range) | Round 2 median (range) | Throughput delta | Peak RSS (R1 -> R2) | Verdict |
|---|---:|---:|---:|---:|---|
| Training fwd+bwd (`4x[4,1024]`, 16,384 tok) | 12.120s (11.412–12.825s), 1,351.8 tok/s | 10.343s (10.130–10.704s), 1,584.1 tok/s | **1.172x (+17.2%, -14.7% wall)** | 2,953 -> 3,091 MB (+138 MB) | Faster (zero overlap) |
| Eval forward (`2x2048`, 4,096 tok, `W=1024`) | 0.885s (0.819–0.955s), 4,625.9 tok/s | 0.902s (0.806–0.917s), 4,541.2 tok/s | 0.982x (-1.8%) | 1,446 -> 1,446 MB | No measurable difference |
| Cached `write_steps` (`128` prompt + `128` gen) | 7.516s (7.503–8.135s), 17.0 gen tok/s | 3.195s (3.170–3.267s), 40.1 gen tok/s | **2.353x (+135.3%, -57.5% wall)** | 1,446 -> 1,446 MB | Faster (2.35x, identical output) |

- **Post-Round-2 limiters** (from a separate non-reported `torch.profiler` run on `[4, 1024]` and `write_steps` 128+128):
  - **Training**: MKL/OpenBLAS GEMM now dominates at **67.5%** of total CPU time (`aten::mm` 52.2%, `aten::bmm` 10.1%, `aten::addmm_` 4.0%, `aten::baddbmm_` 1.2%; total profiled micro-batch fell from 3.025s to 2.519s). Every remaining non-GEMM op is <=5%.
  - **Cached generation**: `aten::linear` / `aten::mm` (`1x384` gemvs, 47.4% CPU total) plus PyTorch per-op dispatch/view overhead across 256 single-token steps (`as_strided`, `view`, `select`, `transpose`, `add`/`mul`). All four pre-Round-2 generation bottlenecks (`spelling`, `HierarchicalHead`, KV-cache `cat`, `count_step`) vanished from the Top 15. Further single-token speedup would require batched prompt prefill or a C step loop bypassing per-op Python/ATen dispatch.
