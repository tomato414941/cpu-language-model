# Closed-loop generation soundness check (`generation_check.py`)

Run on 2026-12-07. Evaluates whether a trained checkpoint stays healthy when generating from its own output distribution (`temperature=1.0, top_k=0`) across 20 deterministic held-out prefixes stratified across all six Paloma categories (`web`, `encyclopedia`, `papers`, `posts`, `books`, `news`) in `paloma-val-sample-0ee493497ff12446`.

## Design

Each held-out document provides a 128-token prefix (`[BOS, *doc[:128]]`) paired with its real 256-token human continuation:

1. **Primary metric (`zlib_ratio`)**: raw DEFLATE (`wbits=-15`, 32 KiB window, no header/checksum) compressed bits per byte of the generated continuation divided by raw DEFLATE compressed bits per byte of the strictly equal-byte-length human continuation from the same document. Needs no n-gram or domain-specific thresholds: a calibrated model sits near `1.0`, repetition loops collapse toward `0.05–0.30`, and off-manifold noise rises well above `1.0`.
2. **Secondary metrics (zero extra model passes during generation)**:
   - Closed-loop `self_bpb` and equal-weight second-half/first-half `self_bpb_late_ratio`, plus `self_vs_human_bpb` paired against human BPB under the exact same adaptation policy (`human_prompt_only_bpb` for post-hoc adaptive predictors).
   - Open-loop `human_bpb` on the exact same 256-token continuations.
   - Distribution and termination diagnostics: `max_logprob_norm_err`, `zero_prob_targets`, `non_finite_steps`, `eos_rate`, `zero_byte_rate`, `mean_tokens_ratio`, `tokens_per_second`, and `peak_rss_mb`.

## Calibration on real 4-hour checkpoints

All runs used `--data data-v2x16k --prompts 20 --prefix-tokens 128 --tokens 256 --seed 0` on the same 2-vCPU evaluation server (~3.8–4.0 min/run, ~1.5–2.1 GB peak RSS, `max_logprob_norm_err = 1e-6`, `zero_prob_targets = 0`, `non_finite_steps = 0` across all 7 arms):

| Arm | `T` | `human_bpb` | `zlib_ratio` | `zlib_ratio` min–max | `self_bpb` | `self_vs_human_bpb` | `self_bpb_late_ratio` | `eos_rate` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-COUNT `base` (4h) | 1.0 | 1.5768 | 1.0953 | 0.868–1.223 | 1.6569 | 1.0508 | 1.0260 | 0.00 | 23.0 | 1,466 MB |
| `count_native` (4h) | 1.0 | 1.5129 | 1.1076 | 0.886–1.195 | 1.6764 | 1.1080 | 1.0544 | 0.05 | 21.5 | 2,034 MB |
| **Decoupled `--count-output` (4h)** | 1.0 | **1.5061** | **1.0978** | **0.931–1.227** | **1.5583** | **1.0347** | **0.9834** | 0.15 | 19.4 | 2,050 MB |
| **Decoupled `--count-output` + post-hoc IC** | 1.0 | **1.5003** | **1.1046** | **0.931–1.238** | **1.5693** | **1.0442** | **1.0355** | 0.15 | 19.6 | 2,061 MB |
| Built-in `--in-context-cache` (4h) | 1.0 | 1.5351 | 1.1083 | 0.937–1.253 | 1.6766 | 1.0922 | 0.9833 | 0.10 | 21.4 | 1,982 MB |
| Decoupled `--count-output` (greedy loop control) | 0.0 | 1.5061 | **0.2251** | **0.056**–1.017 | **0.0787** | **0.0523** | **0.1925** | 0.05 | 21.6 | 2,059 MB |
| Built-in `--in-context-cache` (greedy loop control) | 0.0 | 1.5351 | **0.1362** | **0.056–0.304** | **0.1298** | **0.0846** | **0.3850** | 0.00 | 22.1 | 2,036 MB |

## Findings

- **Tight healthy baseline near the theoretical fixed point (`1.0`)**: across all five `T=1.0` checkpoints (100 continuations total), `zlib_ratio` sat tightly in `1.095–1.108` (every single prompt in `[0.868, 1.253]`), `self_vs_human_bpb` sat in `1.035–1.108`, and `self_bpb_late_ratio` sat in `0.983–1.054` (matching open-loop `human_bpb_late_ratio = 0.980–0.995`). The slight `~1.10` excess in `zlib_ratio` reflects a 4-hour CPU model's slightly higher lexical entropy relative to human prose.
- **5x–20x separation on real repetition-loop collapse**: keeping the exact same checkpoint (`human_bpb = 1.5061`) under greedy decoding (`T=0.0`) dropped `zlib_ratio` from `1.0978` to `0.2251` (`min = 0.0559`), `self_vs_human_bpb` from `1.0347` to `0.0523`, and `self_bpb_late_ratio` from `0.9834` to `0.1925`. Under built-in `--in-context-cache` at `T=0.0`, self-reinforcing suffix copying trapped **all 20/20 prompts** (`zlib_ratio = 0.1362`, worst-to-best range `0.056–0.304`), whereas `count_out_4h` at `T=0.0` still escaped on at least one prompt (`max = 1.017`).
- **Decoupled `--count-output` + post-hoc `--in-context-cache` verified sound in closed loop**: adding post-hoc prompt-only `--in-context-cache` improved open-loop `human_bpb` (`1.5061 -> 1.5003`) while preserving identical closed-loop soundness (`zlib_ratio = 1.1046`, `min = 0.9308`, `self_vs_human_bpb = 1.0442`, `self_bpb_late_ratio = 1.0355`).
- **Built-in `--in-context-cache` nuance**: at pure `T=1.0`, the trained built-in gate did not collapse (`zlib_ratio = 1.1083`), but at `T=0.0` its self-reinforcement was markedly stronger than the baseline (`zlib_ratio = 0.1362` vs `0.2251`, max prompt `0.304` vs `1.017`). Running `generation_check.py` at `T=1.0` (exact distribution `q`) catches intrinsic distribution pathologies, and pairing with low-temperature checks reveals attractor strength when comparing architectures.
