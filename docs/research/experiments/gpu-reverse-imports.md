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
- **Follow-up (isolation):** Both isolation arms (`--doc-mask --skyladder` without `--pack-tails`, and `--exclusive-attention --pair-signs` without `--stem`) were subsequently run and both regressed against `rc_base`; see below.

## Isolation follow-up: dropping `--pack-tails` and `--stem` (`2026-12-15` to `2026-12-16`)

To test whether `--pack-tails` and `--stem` alone caused the regressions above, we ran two controlled 4-hour isolation arms against `rc_base` (`42.81M` tokens) on the same 4-vCPU `7.6 GiB` RAM AVX2 Linux host, same `v2x16k` tokenizer, same 24-part nine-source real-code mixture, and identical `w384-l10` `hybrid-pairs` + 3B `f=6` `compact-v2` real-code `COUNT` recipe:

- **`iso_docmask_sky`** (`ab-4h-r2-iso-docmask-sky`): `--doc-mask --skyladder-start 128 --skyladder-full 0.6` (dropping `--pack-tails`; `42.96M` tokens / `2,622` steps, `+0.3%` vs `rc_base`, peak RSS `6,671 MiB`).
- **`iso_excl_signs`** (`ab-4h-r2-iso-excl-signs`): `--exclusive-attention --pair-signs` (dropping `--stem`; `42.65M` tokens / `2,603` steps, `-0.4%` vs `rc_base`, peak RSS `6,745 MiB`).

### Canonical `knowledge-en-part-2` (`mixing.py models`, `selection-05cd62cea5a690b1`)

Relative KE2 gain in the second-to-rightmost column is reported against own-cached `iso_docmask_sky` (`+0.00%` baseline in the 3-way plain table; `+0.00%` in the 3-way `+ alpha_rc` table is own-cached `iso_docmask_sky + alpha_rc`). The rightmost column reports exact `evaluation.improvement` vs `rc_base` (or `rc_base + alpha_rc`) in the matching mode.

| Arm (4h, `w384-l10`, 3B `f=6` `compact-v2`) | Mode | `qa_bpb` (`stem` / `nonstem` / `gen`) | `math_bpb` | `code_bpb` | Paloma `text` | KE2 vs `iso_docmask_sky` cached | Exact KE2 vs `rc_base` |
|---|---|---|---:|---:|---:|---:|---:|
| `rc_base` (`42.81M` tok) | alone | `1.8744` (`2.0230` / `1.8232` / `1.5876`) | `1.2074` | `1.2565` | `1.4279` | `-1.25%` | `0.00%` |
| `iso_docmask_sky` (`42.96M` tok) | alone | `1.8901` (`2.0529` / `1.8287` / `1.5913`) | `1.2059` | `1.2459` | `1.4248` | `-1.25%` | `+0.00%` |
| `iso_excl_signs` (`42.65M` tok) | alone | `1.9250` (`2.0944` / `1.8621` / `1.5953`) | `1.2071` | `1.2547` | `1.4276` | `-1.85%` | `-0.59%` |
| `rc_base` + `alpha_rc` (`128 MiB`) | alone | `1.8743` (`2.0232` / `1.8230` / `1.5868`) | `1.2073` | `1.2426` | `1.4276` | `-1.21%` | `0.00%` |
| `iso_docmask_sky` + `alpha_rc` (`128 MiB`) | alone | `1.8898` (`2.0531` / `1.8282` / `1.5908`) | `1.2059` | `1.2323` | `1.4245` | `-1.21%` | `+0.00%` |
| `iso_excl_signs` + `alpha_rc` (`128 MiB`) | alone | `1.9248` (`2.0945` / `1.8617` / `1.5945`) | `1.2070` | `1.2412` | `1.4274` | `-1.81%` | `-0.59%` |
| **`rc_base`** | + own caches | **`1.8464`** (`2.0029` / `1.8013` / `1.5440`) | `1.1969` | `1.2389` | `1.4095` | **`+0.13%`** | `0.00%` |
| `iso_docmask_sky` | + own caches | `1.8626` (`2.0272` / `1.8125` / `1.5485`) | `1.1981` | `1.2333` | `1.4082` | `+0.00%` | `-0.13%` |
| `iso_excl_signs` | + own caches | `1.8933` (`2.0618` / `1.8431` / `1.5527`) | `1.1982` | `1.2377` | `1.4095` | `-0.45%` | `-0.58%` (paired: `-0.62%`) |
| **`rc_base` + `alpha_rc`** | + own caches | **`1.8465`** (`2.0032` / `1.8014` / `1.5434`) | `1.1970` | `1.2284` | `1.4096` | **`+0.13%`** | `0.00%` |
| `iso_docmask_sky` + `alpha_rc` | + own caches | `1.8626` (`2.0275` / `1.8125` / `1.5482`) | `1.1982` | `1.2225` | `1.4083` | `+0.00%` | `-0.13%` |
| `iso_excl_signs` + `alpha_rc` | + own caches | `1.8934` (`2.0620` / `1.8431` / `1.5522`) | `1.1983` | `1.2274` | `1.4096` | `-0.46%` | `-0.58%` |
| `iso_docmask_sky + rc_base` (paired) | + own caches | `1.8362` (`1.9968` / `1.7892` / `1.5262`) | `1.1809` | `1.2155` | `1.3969` | `+1.11%` | `+0.98%` |
| `iso_excl_signs + rc_base` (3-way) | + own caches | `1.8486` (`2.0126` / `1.7991` / `1.5326`) | `1.1823` | `1.2218` | `1.3991` | `+0.80%` | `+0.67%` |
| `iso_docmask_sky + iso_excl_signs + rc_base` | + own caches | `1.8405` (`2.0045` / `1.7915` / `1.5232`) | `1.1747` | `1.2104` | `1.3935` | `+1.29%` | `+1.16%` |
| `iso_docmask_sky + iso_excl_signs + rc_base` + `alpha_rc` | + own caches | `1.8407` (`2.0048` / `1.7916` / `1.5230`) | `1.1749` | `1.2021` | `1.3937` | `+1.27%` | `+1.14%` |

*(In the paired `iso_excl_signs` vs `rc_base` run, own-cached `rc_base` scored `+0.61%` on own-cached `iso_excl_signs`, corresponding to `-0.62%` for `iso_excl_signs` vs `rc_base`.)*

### Additional checks (`score.py`, `generation_check.py`, and learned gates)

- **`score.py` (plain / `+in-context-cache` / `+alpha_realcode`)**:
  - `iso_docmask_sky`: plain `qa 1.8901 / math 1.2059 / code 1.2459 / val 1.2416`; `+in-context-cache` `qa 1.8671 / math 1.2013 / code 1.2454 / val 1.2384`; `+alpha_realcode` `qa 1.8898 / math 1.2059 / code 1.2323 / val 1.2417`.
  - `iso_excl_signs`: plain `qa 1.9250 / math 1.2071 / code 1.2547 / val 1.2439`; `+in-context-cache` `qa 1.9017 / math 1.2032 / code 1.2541 / val 1.2407`; `+alpha_realcode` `qa 1.9248 / math 1.2070 / code 1.2412 / val 1.2440`.
- **Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)**:
  - `iso_docmask_sky`: `human_bpb 1.4475`, `zlib_ratio 1.0968` (`min 0.9538`), `zero_prob_targets = 0`, `non_finite_steps = 0`.
  - `iso_excl_signs`: `human_bpb 1.4478`, `zlib_ratio 1.0666` (`min 0.5399` — repetition collapse on 1 of 3 `books` prompts, `books` mean `0.8431`, `eos_rate = 0.15`), `zero_prob_targets = 0`, `non_finite_steps = 0`.
- **Learned gate diagnostics (`scored.pt`)**:
  - `iso_docmask_sky`: `count_gates = [0.8823, 0.9349, 0.1446]`.
  - `iso_excl_signs`: `count_gates = [0.9485, 0.9731, 0.0953]`, `exclusive_shares` `tanh = [0.4287, 0.1621, 0.2900, 0.2819, 0.3801]`.

### Isolation conclusion

- **Dropping `--pack-tails` did not rescue `gpu_hygiene`.** Throughput fell back to baseline (`42.96M` vs `42.81M` tokens), while `qa_bpb` remained `+0.84%` worse alone (`+0.88%` own-cached), yielding `+0.00%` alone / `-0.13%` own-cached vs `rc_base`. Thus `--doc-mask` + `--skyladder` itself hurts QA on `hybrid-pairs`.
- **Dropping `--stem` did not rescue `gpu_arch`.** At matched token budget (`42.65M` vs `42.81M` tokens), `qa_bpb` deteriorated by `+2.70%` alone (`1.9250` vs `1.8744`, worse than `gpu_arch`'s `1.9042`) while `math`, `code`, and `text` were flat, yielding `-0.59%` alone / `-0.58%` cached (3-way) / `-0.62%` cached (paired) and triggering a `books` repetition collapse (`zlib_ratio_min = 0.5399`). Thus `--exclusive-attention` and/or `--pair-signs` directly damage QA and generation stability on single-head (`n_head=1`) `hybrid-pairs`.
- **Decision:** Reject all six GPU reverse-import flags (`--doc-mask`, `--pack-tails`, `--skyladder`, `--exclusive-attention`, `--pair-signs`, `--stem`) for the mainline CPU `hybrid-pairs` recipe; keep the `rc_base` recipe unchanged.
