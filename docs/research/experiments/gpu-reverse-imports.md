# GPU reverse-imports 4-hour screening (`2026-12-15`)

Do recent GPU training hygiene and architecture reverse-imports improve our 4-hour real-code 3B `COUNT` `hybrid-pairs` model on CPU?

We tested two bundles implemented on `5c5e5d1` against the controlled real-code 4-hour baseline (`rc_base`, `ab-4h-r2-realcode-count3b-newcode`) on the same 4-vCPU `7.6 GiB` RAM AVX2 Linux host, same `v2x16k` tokenizer, same 24-part nine-source real-code mixture, and identical training recipe (`w384-l10` `hybrid-pairs`, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998 --count-table runs/count-v2x16k-3b-f6-realcode-compact --count-table-mmap --count-output --workers 1`):

- **`rc_base`** (`ab-4h-r2-realcode-count3b-newcode`): baseline (`42.81M` tokens / `2,613` steps, peak RSS `6,428 MiB`).
- **`gpu_hygiene`** (`ab-4h-r2-gpu-hygiene`): `--doc-mask --pack-tails --skyladder-start 128 --skyladder-full 0.6` (`45.43M` tokens / `2,773` steps, `+6.1%` tokens, peak RSS `7,029 MiB`).
- **`gpu_arch`** (`ab-4h-r2-gpu-arch`): `--exclusive-attention --pair-signs --stem` (`40.91M` tokens / `2,497` steps, `-4.4%` tokens, peak RSS `6,901 MiB`).

## Canonical `knowledge-en-part-2` (`mixing.py models`, `selection-05cd62cea5a690b1`)

Relative KE2 gain in the rightmost column is reported against own-cached `gpu_hygiene` (`+0.00%` baseline in the 3-way plain table; `+0.00%` in the 3-way `+ alpha_rc` table is own-cached `gpu_hygiene + alpha_rc`).

| Arm (4h, `w384-l10`, 3B `f=6` `compact-v2`) | Mode | `qa_bpb` (`stem` / `nonstem` / `gen`) | `math_bpb` | `code_bpb` | Paloma `text` | KE2 vs `gpu_hygiene` cached |
|---|---|---|---:|---:|---:|---:|
| `rc_base` (`42.81M` tok) | alone | `1.8744` (`2.0230` / `1.8232` / `1.5876`) | `1.2074` | `1.2565` | `1.4279` | `-1.32%` |
| `gpu_hygiene` (`45.43M` tok) | alone | `1.8862` (`2.0303` / `1.8358` / `1.6044`) | `1.2026` | `1.2492` | `1.4236` | `-1.28%` |
| `gpu_arch` (`40.91M` tok) | alone | `1.9042` (`2.0542` / `1.8529` / `1.6029`) | `1.2175` | `1.2715` | `1.4341` | `-2.16%` |
| `rc_base` + `alpha_rc` (`128 MiB`) | alone | `1.8743` (`2.0232` / `1.8230` / `1.5868`) | `1.2073` | `1.2426` | `1.4276` | `-1.27%` |
| `gpu_hygiene` + `alpha_rc` (`128 MiB`) | alone | `1.8859` (`2.0304` / `1.8355` / `1.6030`) | `1.2026` | `1.2365` | `1.4235` | `-1.24%` |
| `gpu_arch` + `alpha_rc` (`128 MiB`) | alone | `1.9040` (`2.0545` / `1.8524` / `1.6021`) | `1.2173` | `1.2584` | `1.4338` | `-2.12%` |
| **`rc_base`** | + own caches | **`1.8483`** (`2.0031` / `1.8040` / `1.5462`) | `1.1960` | `1.2385` | `1.4093` | **`+0.05%`** |
| `gpu_hygiene` | + own caches | `1.8607` (`2.0134` / `1.8171` / `1.5583`) | `1.1950` | `1.2333` | `1.4066` | `+0.00%` |
| `gpu_arch` | + own caches | `1.8753` (`2.0308` / `1.8334` / `1.5559`) | `1.2068` | `1.2492` | `1.4149` | `-0.68%` |
| **`rc_base` + `alpha_rc`** | + own caches | **`1.8484`** (`2.0034` / `1.8040` / `1.5456`) | `1.1961` | `1.2281` | `1.4094` | **`+0.05%`** |
| `gpu_hygiene` + `alpha_rc` | + own caches | `1.8607` (`2.0136` / `1.8171` / `1.5574`) | `1.1951` | `1.2231` | `1.4068` | `+0.00%` |
| `gpu_arch` + `alpha_rc` | + own caches | `1.8754` (`2.0311` / `1.8334` / `1.5552`) | `1.2069` | `1.2393` | `1.4149` | `-0.68%` |
| `gpu_hygiene + rc_base` | + own caches | `1.8308` (`1.9845` / `1.7862` / `1.5310`) | `1.1778` | `1.2129` | `1.3915` | `+1.33%` |
| `gpu_arch + rc_base` | + own caches | `1.8379` (`1.9933` / `1.7939` / `1.5303`) | `1.1820` | `1.2209` | `1.3977` | `+0.93%` |
| `gpu_hygiene + gpu_arch + rc_base` | + own caches | `1.8286` (`1.9828` / `1.7842` / `1.5247`) | `1.1732` | `1.2073` | `1.3880` | `+1.60%` |
| `gpu_hygiene + gpu_arch + rc_base` + `alpha_rc` | + own caches | `1.8288` (`1.9832` / `1.7843` / `1.5244`) | `1.1734` | `1.1999` | `1.3882` | `+1.57%` |

## Additional checks (`score.py`, `generation_check.py`, and learned gates)

- **`score.py` (+ online in-context cache)**:
  - `gpu_hygiene`: plain `qa 1.8862 / math 1.2026 / code 1.2492 / val 1.2474`; `+in-context-cache` `qa 1.8669 / math 1.1992 / code 1.2488 / val 1.2442`.
  - `gpu_arch`: plain `qa 1.9042 / math 1.2175 / code 1.2715 / val 1.2506`; `+in-context-cache` `qa 1.8847 / math 1.2123 / code 1.2708 / val 1.2472`.
- **Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)**:
  - `rc_base`: `human_bpb 1.4511`, `zlib_ratio 1.1169` (`min 0.9845`), `zero_prob_targets = 0`, `non_finite_steps = 0`.
  - `gpu_hygiene`: `human_bpb 1.4506`, `zlib_ratio 1.1160` (`min 1.0148`), `zero_prob_targets = 0`, `non_finite_steps = 0`.
  - `gpu_arch`: `human_bpb 1.4592` (`+0.56%` worse), `zlib_ratio 1.0836` (`min 1.0040`), `zero_prob_targets = 0`, `non_finite_steps = 0`.
- **Learned gate diagnostics (`scored.pt`)**:
  - `gpu_hygiene`: `count_gates = [0.9483, 0.9795, 0.1061]` (matching `rc_base`'s `[0.9592, 0.9815, 0.0999]`).
  - `gpu_arch`: `stem_embeds.{0,2,4,6,8}` active rows `0.997` with `mean_abs` `0.988–1.022`; `exclusive_shares` `tanh = [0.4222, 0.1537, 0.3114, 0.2931, 0.2790]`; `count_gates` rose to `[1.2707, 1.3811, 0.1026]`, indicating the trunk relied more heavily on the external `COUNT` residual.

## Findings

- **Neither GPU reverse-import bundle wins as a package on CPU `hybrid-pairs`.**
- **`gpu_hygiene` is a near-tie with a clean domain split (`+0.04%` alone, `-0.05%` own-cached vs `rc_base`).** SkyLadder (`128 -> 1024` over the first `60%` of training) delivered `+6.1%` more tokens (`45.43M` vs `42.81M`), lowering `text` (`-0.30%`, `posts -1.29%`), `math` (`-0.40%`), and `code` (`-0.58%`), but `qa_bpb` regressed by `+0.63%` (`gen_qa +1.06%`, `nonstem_qa +0.69%`, `stem_qa +0.36%`). Because `hybrid-pairs` uses `length=1024` and only half of its layers are attention, SkyLadder's throughput gain is modest (`+6.1%`), while `--pack-tails` may have shifted effective document length/source mix toward shorter posts at the expense of QA.
- **`gpu_arch` regressed sharply across every category (`-0.84%` alone, `-0.73%` own-cached vs `rc_base`).** Losses on `qa_bpb` (`+1.59%`), `code_bpb` (`+1.19%`), `math_bpb` (`+0.84%`), and `text` (`+0.43%`) far exceed the `-4.4%` token deficit (`40.91M` vs `42.81M`). The likely primary culprit is `--stem`: it halves the dense SwiGLU `c_fc` projection on even layers (`0, 2, 4, 6, 8`), bypasses the fused native `swiglu_rms_norm` kernel, and replaces contextual gating with `15.7M` sparse unigram lookup parameters that are largely redundant with `wte`, `value_embeds`, `pairs`, and the 3B `COUNT` table.
- **Model diversity remains strong in ensembles.** Combining `gpu_hygiene + rc_base` gained `+1.28%` over own-cached `rc_base` (`+1.33%` over `gpu_hygiene`), and the 3-way ensemble reached `+1.55%` over `rc_base` (`+1.60%` over `gpu_hygiene`; `code_bpb 1.1999` with `alpha_rc`).
- **Next step (isolation):** Run two 4-hour follow-up arms against `rc_base`: (1) `--doc-mask --skyladder-start 128 --skyladder-full 0.6` without `--pack-tails`, and (2) `--exclusive-attention --pair-signs` without `--stem`.
