# Model size

Which size of the line's model gains most at each training length? Gains are the evaluation's, on the selection unless the reserve is named ([terms](../README.md#terms)). Under knowledge-en-1, only width 512 against width 384 at 16 hours had the other sign (-0.03%).

## At 4 hours

Run on 2026-11-14. In a one-hour budget a wider model lost (width 320: -2.65% in the loop). Does a larger model pay at a longer budget, on CPUs where every extra operation costs tokens read?

Four runs learned at once on one 8-vCPU server, two processors each, for 4 hours, at rate 0.3 of the recipe falling from the start, with v1. They are compared with width 256 with 4 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 256, 4 layers | 1 | 159M | 2.2 GB | base | base |
| width 320 | 1.4 | 119M | 2.5 GB | +0.22% | +0.33% |
| width 384 | 1.9 | 90M | 2.8 GB | -0.16% | -0.17% |
| width 256, 6 layers | 1.5 | 115M | 2.4 GB | +0.24% | +0.38% |

The same day, product-key memory layers ran on the same terms against width 256 with 4 layers. A layer's table had 262,144 or 1,048,576 rows, and eight rows were read a token. With the caches and alone, the layers lost 0.74% and 0.94% (262,144 rows), 0.87% and 0.97% (1,048,576 rows), and 0.53% and 0.74% (6 layers with 262,144 rows). The memory slows each update, so fewer tokens are read in the 4 hours.

## At 16 hours

Width 256 with 6 layers (run on 2026-11-15 and 16) is compared with 4 layers (run on 2026-11-14). Each learned alone on main, 16 hours planned, at rate 0.25 of the recipe falling from the start, with v1:

| model | compute a token | tokens | with the caches | model alone |
|---|---|---|---|---|
| width 256, 4 layers | 1 | 446M | base | base |
| width 256, 6 layers | 1.5 | 306M | +1.02% | +1.25% |

The model alone with 6 layers is better in every category, most in math (+3.4%) and code (+2.3%).

With v2x16k (run on 2026-11-17), four runs learned at once on one 8-vCPU server, two processors each, with the same recipe. They are compared with width 256 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 256, 6 layers | 372M | 2.5 GB | base | base |
| width 256, 8 layers | 289M | 2.7 GB | +0.63% | +0.75% |
| width 320, 6 layers | 268M | 2.9 GB | +0.74% | +0.92% |
| width 384, 6 layers | 206M | 3.3 GB | +1.23% | +1.46% |

Width 384 with 6 layers is better alone in every category. 8 layers lose 3.1% in stem_qa and gain most in math and code.

A second group of three learned at once on the same terms. They are compared with width 384 with 6 layers:

| model | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|
| width 384, 6 layers | 237M | 3.3 GB | base | base |
| width 512, 6 layers | 148M | 4.2 GB | +0.08% | +0.08% |
| width 384, 8 layers | 183M | 3.6 GB | +0.99% | +1.16% |

At width 384, 8 layers are better alone in every category, most in stem_qa (+2.2%) and nonstem_qa (+2.1%). Width 512 is a little better in the questions and a little worse in Paloma's text. It is level with width 384.

## At 32 hours

With v2x16k, width 256 with 6 layers (main, 597M tokens) is compared with 4 layers (lab, 1,057M tokens): +0.66% with the caches, +0.89% for the model alone. The 6 layers gain most in code (+5.2%) and math (+2.3%), and lose in stem_qa (-2.4%) and nonstem_qa (-1.2%).

Width 256 with 8 layers learned for 32 hours on lab too (run on 2026-11-17 and 18, 563M tokens, peak memory 2.7 GB).

- Against 4 layers on the same machine, it gains 2.16% with the caches and 2.49% for the model alone.
- Against 6 layers, it gains 1.51% and 1.63%. It is better alone in every category, most in code (+3.6%) and math (+3.5%).
- Lab reads faster than main, where the 6 layers learned. With a third more computation a token, the 8 layers still read only 6% fewer tokens.
- At 16 hours, 8 layers had gained 0.63% and 0.75% on 6.

Width 320 with 6 layers learned for 32 hours on main (run on 2026-11-17 to 19, 442M tokens, peak memory 3.0 GB).

- Against width 256 with 6 layers on the same machine, it gains 1.57% with the caches and 1.67% for the model alone. It is better alone in every category, most in stem_qa (+3.7%) and nonstem_qa (+3.3%).
- Against 8 layers at width 256, it gains 0.06% and 0.03% (0.10% and 0.06% on the reserve). It is level, though it read 22% fewer tokens on the slower machine.
- It is better than 8 layers in stem_qa (+1.8%) and nonstem_qa (+2.7%), worse in math (-1.7%) and code (-1.3%), and 0.1% worse in Paloma's text.

Three runs learned at once on one 8-vCPU server, two processors each, as at 16 hours (run on 2026-11-18 and 19). They are compared with width 384 with 8 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 355M | 3.7 GB | base | base |
| width 384, 10 layers | 1.24 | 290M | 4.0 GB | +0.16% | +0.30% |
| width 448, 8 layers | 1.29 | 280M | 4.1 GB | -0.45% | -0.40% |

- The reserve gives the same: +0.16% and +0.31% for 10 layers, -0.34% and -0.29% for width 448.
- The 10 layers gain in code (+2.3%) and gen_qa (+1.1%), and lose in nonstem_qa (-2.2%) and news (-2.1%). Under knowledge-en-1, where news counts, they would be level (+0.03% and +0.07%).
- Width 448 loses in math (-1.8%) and nonstem_qa (-2.2%), and is level in Paloma's text.

Width 384 with 8 layers at 32 hours is better alone than the same model at 16 hours by 2.24% (2.14% with the caches), in every category. It is also better, in every category, than the earlier models that learned on other machines with two processors each:

- by 2.50% alone (2.27% with the caches) than 8 layers at width 256 of 32 hours,
- by 2.46% (2.20%) than width 320 with 6 layers of 32 hours,
- by 2.48% (2.24%) than 6 layers at width 256 learned for 64 hours.

It read 355M tokens, against their 563M, 442M and 1,085M.

Width 256 with 6 layers learned again for 32 hours, on two processors of a 4-vCPU OVHcloud VPS (run on 2026-11-18 to 20, 547M tokens, against main's 597M).

- It scores 0.16% better alone than main's run (0.25% on the reserve), and 0.17% and 0.25% better with the caches.
- It is 2.2% to 2.7% better in stem_qa, 1.0% worse in news and 0.1% worse in Paloma's text.
- Two runs of the same recipe on two machines thus differ by about 0.2%, as much as 10 layers gain on 8 at width 384.

Beside it on the same VPS, the same model learned with a product-key memory layer of 262,144 rows. Eight rows were read a token, and the layer added 67M parameters in tables.

- Against the model without it, it scores -0.18% with the caches and -0.17% for the model alone (-0.21% and -0.14% on the reserve). It is a little worse in most categories.
- It read 478M tokens, 13% fewer, and peaked at 3.3 GB against 2.5 GB.

## At 64 hours

The three models of the 32-hour table learned for 64 hours, three at once on one 8-vCPU server, two processors each (run from 2026-11-18 to 21). They are compared with width 384 with 8 layers:

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 733M | 3.9 GB | base | base |
| width 384, 10 layers | 1.24 | 600M | 4.3 GB | +0.22% | +0.28% |
| width 448, 8 layers | 1.29 | 580M | 4.5 GB | -0.16% | -0.13% |

- The reserve gives the same: +0.22% and +0.25% for 10 layers, -0.14% and -0.24% for width 448.
- The 10 layers gain in stem_qa (+3.2%, +2.7% on the reserve), and lose in nonstem_qa (-0.6%, -1.1%) and code (-0.9%, -0.5%). At 32 hours they gained in code and gen_qa instead.
- Width 448 loses in nonstem_qa (-1.0%, -1.2%) and math (-0.9%, -1.0%), and gains 0.2% in Paloma's text.

Each model gains 1.8% to 2.05% alone on its run of 32 hours ([training-length](training-length.md)). Width 384 with 8 layers of 64 hours is better than 6 layers at width 256 of 64 hours by 4.22% alone and 3.88% with the caches (4.33% and 3.91% on the reserve). It is better in every category, most in code (+9.1%) and math (+6.9%), though it read 733M tokens against their 1,085M.

## At 128 hours

Width 384 with 10 layers learned for 128 hours on the four processors of the same 4-vCPU OVHcloud VPS as the 8-layer 128-hour run (run from 2026-11-25 to 30, with the same pre-loop-findings recipe, v2x16k and rate 0.25; stopped at 99.09 hours on 2026-11-29 and resumed from its saved state). They are compared with width 384 with 8 layers at 128 hours ([training-length](training-length.md)):

| model | compute a token | tokens | peak memory | with the caches | model alone |
|---|---|---|---|---|---|
| width 384, 8 layers | 1 | 1,657M | 4.0 GB | base | base |
| width 384, 10 layers | 1.24 | 1,225M | 4.4 GB | +0.62% | +0.67% |

- The reserve gives a slightly larger gain: +0.72% with the caches and +0.78% for the model alone.
- In the form that writes (with the four-source corpus index), 10 layers gain +0.66% on the selection and +0.81% on the reserve ([writing](writing.md)).
- The model alone with 10 layers gains most in math (+1.7%, +1.5% on the reserve) and code (+1.3%, +1.0%), gains in nonstem_qa (+0.9%, +1.2%), gen_qa (+0.4%, +1.4%) and Paloma's text (+0.5%, +0.5%), and is level in stem_qa (-0.3%, +0.1%).
- Mixing the 8-layer and 10-layer 128-hour models together with the caches and corpus index gains +1.57% on the selection and +1.65% on the reserve over 8 layers with the caches and index.

## Findings

- A little more computation a token (1.4 to 1.5 times) gains about 0.2% at 4 hours, where it lost at one hour, and about 1% at 16 hours, though it reads a third fewer tokens. The longer the training, the larger the best model.
- At width 256, 8 layers gain more than twice as much on 6 at 32 hours (1.5% to 1.6%) as at 16 hours (0.6% to 0.75%).
- At 32 hours, widening from 256 to 320 gains as much as deepening from 6 to 8 layers (1.6% to 1.7% alone). The width gains in the questions, the depth in math and code.
- Learning 6 layers for 64 hours instead of 32 gains as much as either ([training-length](training-length.md)).
- At 16 hours, the gains keep growing with the model. Width 384 with 6 layers reads 45% fewer tokens than width 256 and is 1.5% better alone. 8 layers at width 384 gain another 1.2%. Widening from 256 to 384 pays before deepening. Beyond 384, width 512 gains next to nothing at 16 hours, while 8 layers do.
- At 32 hours, width 384 with 8 layers is 2.2% to 2.5% better than every smaller model of 32 hours, and than 6 layers at width 256 learned twice as long. Beyond it the gains stop. 10 layers add 0.2% to 0.3% for 24% more computation a token, and width 448 loses 0.3% to 0.45%.
- At 64 hours the order holds. 10 layers add 0.2% to 0.4% at width 384, in other categories than at 32 hours, and width 448 loses 0.1% to 0.25%.
- At 128 hours on the same machine, 10 layers pull clearly ahead of 8: +0.62% to +0.81% across all three scoring forms on selection and reserve, even though they read 26% fewer tokens (1,225M against 1,657M).
- Training memory limits the size on the 4 GB machines. Width 384 with 6 layers peaks at 3.3 GB, too close to the 3.4 GB that such a machine leaves free, and 8 layers peak at 3.6 GB.
- Two runs of the same recipe on two machines differ by about 0.2%. At 32 and 64 hours the 0.2% to 0.3% lead of 10 layers over 8 sat near that noise floor; by 128 hours the lead reaches 0.6% to 0.8% and is clear.
- The memory layers do not pay. They lose 0.5% to 1% at 4 hours and 0.1% to 0.2% at 32 hours, slowing each update and taking 0.8 GB more memory.

## Four-hour width and attention-head controls with 3B real-code COUNT

Run on 2026-12-16 on a 4-vCPU 7.6 GiB RAM AVX2 Linux host to test two single-variable architecture changes on top of the current 4-hour real-code COUNT baseline (`rc_base`: `ab-4h-r2-realcode-count3b-newcode`, width 384, 10 layers, 1 attention head, `hybrid-pairs`, `v2x16k`, 24-part 9-source real-code mix, 3B `f=6` `compact-v2` real-code COUNT table, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998 --count-table-mmap --count-output --workers 1`):

- **Arm A (`ab-4h-r2-heads4`)**: width 384, 10 layers, `--heads 4` (4 attention heads instead of 1).
- **Arm B (`ab-4h-r2-w256-l10`)**: width 256, 10 layers, 1 attention head (narrower backbone at the same 10-layer depth).

### Training and standalone `score.py` results

| run | config | steps | tokens | peak RSS | qa_bpb (alone / +IC) | math_bpb (alone / +IC) | code_bpb (alone / +IC) | val_bpb (alone / +IC) | Paloma text (alone) |
|---|---|---|---|---|---|---|---|---|---|
| `rc_base` | `w384-l10`, `n_head=1` | 2,613 | 42.81M | 6,428 MiB | 1.8744 / — | 1.2074 / — | 1.2565 / — | — | 1.4279 |
| `ab-4h-r2-heads4` | `w384-l10`, `n_head=4` | 2,569 | 42.09M | 6,850 MiB | 1.9083 / 1.8781 | 1.2271 / 1.2201 | 1.2583 / 1.2570 | 1.2551 / 1.2502 | 1.4419 |
| `ab-4h-r2-w256-l10` | `w256-l10`, `n_head=1` | 4,558 | 74.68M | 5,588 MiB | 1.8744 / 1.8559 | 1.1725 / 1.1700 | 1.2262 / 1.2262 | 1.2345 / 1.2320 | 1.4142 |

### Paired `knowledge-en-part-2` (with own caches) and `generation_check.py`

| comparison | paired KE2 (cached) | paired KE2 (alone) | cached qa_bpb (stem / nonstem / gen) | cached math / code / text | generation `human_bpb` / `zlib_ratio` (min) |
|---|---|---|---|---|---|
| `rc_base` (vs `heads4`) | base | base | 1.8525 (2.0131 / 1.8044 / 1.5446) | 1.1981 / 1.2374 / 1.4098 | 1.4511 / 1.1169 (0.9845) |
| `ab-4h-r2-heads4` | **-0.87%** | **-1.09%** | 1.8778 (2.0541 / 1.8206 / 1.5501) | 1.2185 / 1.2395 / 1.4200 | 1.4633 / 1.1213 (1.0016), 63.8 tok/s |
| `rc_base` (vs `w256-l10`) | base | base | 1.8480 (2.0037 / 1.8036 / 1.5447) | 1.1953 / 1.2374 / 1.4090 | 1.4511 / 1.1169 (0.9845) |
| `ab-4h-r2-w256-l10` | **+0.86%** | **+1.13%** | 1.8503 (2.0147 / 1.8005 / 1.5325) | 1.1680 / 1.2097 / 1.3992 | 1.4333 / 1.0973 (0.9510), 66.3 tok/s |

All three runs had `zero_prob_targets=0` and `non_finite_steps=0` in `generation_check.py` (`T=1.0`, 20 prompts, 256 tokens).

### Takeaways

- **Arm A (`--heads 4`) is rejected**: it regressed every category (`-0.87%` cached / `-1.09%` alone paired KE2), read 1.7% fewer tokens (42.09M vs 42.81M), and raised peak RSS by +422 MiB (6,850 vs 6,428 MiB). The `--heads` CLI flag was removed in Wave 1B (`0dff704`).
- **Arm B (`w256-l10`) wins at the 4-hour budget via throughput**: reading **+74.4% more tokens** (74.68M vs 42.81M) at **-840 MiB** lower peak RSS (5,588 vs 6,428 MiB), it gained **+0.86% cached / +1.13% alone** paired KE2 (`math` -2.89%, `code` -2.41%, Paloma `text` -0.96%, `qa` flat). Mixing `w256-l10 + rc_base` gained a further +1.12% over `w256-l10` (+2.89% over `heads4` in a 3-way mix).
- **Flagship 16h–24h width stays `w384-l10`**: consistent with the 4h → 16h → 32h → 128h scaling curves above, narrower models win at short wall-clock budgets by reading more tokens, while `w384` pulls decisively ahead at 16h and longer. We therefore keep `w384-l10` as the 16h–24h flagship baseline rather than shrinking width from a 4-hour single-seed run.

## 24-hour MLP hidden width control on 8B real-code COUNT (`2026-12-18 to 2026-12-19`)

Run on the same 8-vCPU `22 GiB` RAM AVX2 Linux host to bracket the per-block MLP hidden dimension (`--mlp-hidden 192 -> 384 -> 768`, from `0.5x` to `1.0x` to `2.0x` model width) as single-variable ablations on top of the 24-hour 8B real-code COUNT flagship (`scale-24h-8vcpu-rc16-count8b-f6-compact`, [count-table.md](count-table.md)). All other settings were held identical (`hybrid-pairs` `w384-l10`, `v2x16k`, 24-slot mix, 8B `f=6` `compact-v2` COUNT table, `--rate 0.25 --decay-over 24 --until 24 --eval-at 8 16 24 --average 0.998 --count-table-mmap --count-output --workers 4`).

### Training, compute, and standalone `score.py` results (`selection-05cd62cea5a690b1`, `context = 2048`)

| run | `mlp_hidden` | dense params | FLOPs / tok | steps (24h) | tokens | avg `tok/s` | peak RSS | `qa_bpb` (plain / `+IC`) | `math_bpb` (plain / `+IC`) | `code_bpb` (plain / `+IC`) | `val_bpb` (plain / `+IC`) | `qa_rc` (plain / `+IC`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| `scale24h_base` | 192 | 49,583,703 | 5.212e+07 | 43,712 | 716.18M | ~8,289 | 13,207 MiB | 1.7520 / 1.7417 | 1.0253 / 1.0247 | 0.9994 / 0.9998 | — / 1.1110 | 31.52% / 32.02% |
| **`mlp384_24h`** | **384** | **51,795,543** (+4.5%) | **6.539e+07** (+25.5%) | **36,098** | **591.43M** (-17.4%) | **~6,845** | **13,637 MiB** (+430 MiB) | **1.7292 / 1.7206** | **1.0136 / 1.0132** | **0.9926 / 0.9930** | **1.1048 / 1.1038** | **33.01% / 33.21%** |
| `mlp768_24h` | 768 | 56,219,223 (+13.4% / +8.5% vs 384) | 9.193e+07 (+76.4% / +40.6% vs 384) | 27,419 | 449.23M (-37.3% / -24.0% vs 384) | ~5,199 | 14,178 MiB (+971 MiB / +541 MiB vs 384) | 1.7459 / 1.7346 | 1.0151 / 1.0145 | 1.0003 / 1.0009 | 1.1074 / 1.1064 | 32.37% / 32.40% |

Checkpoint progressions:
- `scale-24h-8vcpu-rc16-count8b-f6-compact-mlp384`: `8h` (`11,953` steps, `195.84M` tokens), `16h` (`23,742` steps, `388.99M` tokens), `24h` (`36,098` steps, `591.43M` tokens, peak RSS `13,637 MiB`).
- `scale-24h-8vcpu-rc16-count8b-f6-compact-mlp768`: `8h` (`9,130` steps, `149.59M` tokens), `16h` (`18,253` steps, `299.06M` tokens), `24h` (`27,419` steps, `449.23M` tokens, peak RSS `14,178 MiB`).

### Paired `knowledge-en-part-2` (`mixing.py models`, selection and `--reserve`)

| split | model | `qa_bpb` (`stem / nonstem / gen`) | `math_bpb` | `code_bpb` | Paloma `text` | KE2 vs `scale24h_base` (same mode) |
|---|---|---|---|---|---|---:|
| Selection | `scale24h_base` (alone) | 1.7520 (1.9242 / 1.7004 / 1.4155) | 1.0253 | 0.9994 | 1.2950 | base |
| Selection | **`mlp384_24h` (alone)** | **1.7292 (1.8899 / 1.6872 / 1.3961)** | **1.0136** | **0.9926** | **1.2875** | **+0.87%** |
| Selection | `mlp768_24h` (alone) | 1.7459 (1.8936 / 1.7122 / 1.4133) | 1.0151 | 1.0003 | 1.2922 | +0.30% (**-0.57%** vs `mlp384`) |
| Selection | `scale24h_base` (cached) | 1.7447 (1.9200 / 1.6971 / 1.3972) | 1.0247 | 0.9942 | 1.2913 | base |
| Selection | **`mlp384_24h` (cached)** | **1.7223 (1.8848 / 1.6839 / 1.3817)** | **1.0128** | **0.9877** | **1.2843** | **+0.82%** |
| Selection | `mlp768_24h` (cached) | 1.7352 (1.8865 / 1.7051 / 1.3931) | 1.0145 | 0.9928 | 1.2881 | +0.38% (**-0.42%** vs `mlp384`) |
| Selection | `scale24h_base + mlp384_24h` (cached) | 1.7091 (1.8747 / 1.6669 / 1.3713) | 0.9984 | 0.9670 | 1.2726 | +1.85% (+1.04% vs `mlp384`) |
| Selection | `mlp384_24h + mlp768_24h` (cached) | 1.7052 (1.8609 / 1.6714 / 1.3669) | 0.9939 | 0.9692 | 1.2711 | +2.01% (+1.21% vs `mlp384`) |
| Selection | `scale24h_base + mlp384_24h + mlp768_24h` (cached) | 1.7000 (1.8585 / 1.6628 / 1.3653) | 0.9898 | 0.9611 | 1.2668 | +2.37% |
| Reserve | `scale24h_base` (alone) | 1.7483 (1.9160 / 1.6920 / 1.4135) | 1.0236 | 1.0118 | 1.2968 | base |
| Reserve | **`mlp384_24h` (alone)** | **1.7203 (1.8741 / 1.6735 / 1.3990)** | **1.0108** | **1.0031** | **1.2890** | **+0.94%** |
| Reserve | `mlp768_24h` (alone) | 1.7437 (1.8756 / 1.7123 / 1.4195) | 1.0125 | 1.0095 | 1.2940 | +0.29% (**-0.66%** vs `mlp384`) |
| Reserve | `scale24h_base` (cached) | 1.7437 (1.9103 / 1.6925 / 1.4021) | 1.0229 | 1.0064 | 1.2928 | base |
| Reserve | **`mlp384_24h` (cached)** | **1.7173 (1.8690 / 1.6753 / 1.3909)** | **1.0098** | **0.9983** | **1.2857** | **+0.88%** |
| Reserve | `mlp768_24h` (cached) | 1.7363 (1.8711 / 1.7086 / 1.4025) | 1.0119 | 1.0022 | 1.2897 | +0.35% (**-0.50%** vs `mlp384`) |
| Reserve | `scale24h_base + mlp384_24h` (cached) | 1.7056 (1.8623 / 1.6594 / 1.3783) | 0.9953 | 0.9802 | 1.2740 | +1.87% (+1.00% vs `mlp384`) |
| Reserve | `mlp384_24h + mlp768_24h` (cached) | 1.7026 (1.8468 / 1.6653 / 1.3788) | 0.9911 | 0.9785 | 1.2725 | +2.03% (+1.17% vs `mlp384`) |
| Reserve | `scale24h_base + mlp384_24h + mlp768_24h` (cached) | 1.6968 (1.8447 / 1.6567 / 1.3738) | 0.9872 | 0.9724 | 1.2682 | +2.39% |

*(Cached `mlp768_24h` BPBs shown from the 2-way `mlp384_24h` vs `mlp768_24h` run; in the 3-way run with `scale24h_base`, `mlp768_24h` cached was `qa_bpb 1.7356` / `code 0.9939` on selection and `qa_bpb 1.7365` / `code 1.0033` on reserve.)*

Paloma domain breakdown (`alone / cached`):
- `mlp384_24h` **Selection**: `web 1.2996 / 1.2968`, `encyclopedia 1.4282 / 1.4160`, `papers 1.1396 / 1.1266`, `posts 1.7303 / 1.7485`, `books 1.3119 / 1.3105`, `news 1.4925 / 1.4588`.
- `mlp384_24h` **Reserve**: `web 1.3030 / 1.2997`, `encyclopedia 1.3664 / 1.3560`, `papers 1.1677 / 1.1535`, `posts 1.7427 / 1.7606`, `books 1.4400 / 1.4383`, `news 1.4554 / 1.4225`.
- `mlp768_24h` **Selection**: `web 1.3030 / 1.2998`, `encyclopedia 1.4365 / 1.4236`, `papers 1.1469 / 1.1314`, `posts 1.7313 / 1.7492`, `books 1.3245 / 1.3221`, `news 1.5025 / 1.4690`.
- `mlp768_24h` **Reserve**: `web 1.3081 / 1.3041`, `encyclopedia 1.3748 / 1.3629`, `papers 1.1751 / 1.1579`, `posts 1.7441 / 1.7620`, `books 1.4500 / 1.4473`, `news 1.4660 / 1.4338`.

### Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

- `mlp384_24h`: `human_bpb 1.2800` (improved vs `1.2868` base), `zlib_ratio 1.0998`, `zlib_ratio_min 0.9531` (improved vs `0.9281` base; zero repetition collapse across all 20 prompts, max `1.2626`), `self_bpb 1.5262`, `self_vs_human_bpb 1.1923`, `self_bpb_late_ratio 1.0832`, `eos_rate 0.10`, `115.1 tok/s`, peak RSS `4,298 MiB`, `zero_prob_targets = 0`, `non_finite_steps = 0`, `max_logprob_norm_err = 1e-6`.
- `mlp768_24h`: `human_bpb 1.2812`, `zlib_ratio 1.0820`, `zlib_ratio_min 1.0018` (zero repetition collapse across all 20 prompts, max `1.2083`), `self_bpb 1.5050`, `self_vs_human_bpb 1.1747`, `self_bpb_late_ratio 1.0702`, `eos_rate 0.10`, `102.5 tok/s` (`-11.0%` vs `mlp384`), peak RSS `4,361 MiB`, `zero_prob_targets = 0`, `non_finite_steps = 0`, `max_logprob_norm_err = 7.91e-7`.

### Takeaways

- **Clean inverted-U across `192 -> 384 -> 768`; `--mlp-hidden 384` remains the 24h flagship.** Widening `--mlp-hidden` from `192` to `384` passed the `>= +0.4%` alone KE2 gate by more than 2x (**`+0.87%` alone / `+0.82%` cached on selection**; **`+0.94%` alone / `+0.88%` cached on reserve**, `transfer_ratio = 1.08`), lifted 4-choice `qa_rc` by **`+1.49 pp` plain (`33.01%`) / `+1.19 pp` `+IC` (`33.21%`)**, won all 6/6 KE2 categories despite `-17.4%` fewer tokens (`591.43M` vs `716.18M`), and improved closed-loop generation (`human_bpb 1.2800`, `zlib_ratio_min 0.9531`).
- **`--mlp-hidden 768` overshoots the 24h optimum and is rejected.** Doubling again to `768` (`2.0x` width) still beat `192` (`+0.30% / +0.38%` sel, `+0.29% / +0.35%` res), but lost to `mlp384` across every single gate: **`-0.57%` alone / `-0.42%` cached on selection**, **`-0.66%` alone / `-0.50%` cached on reserve**, **`-0.64 pp` plain (`32.37%`) / `-0.81 pp` `+IC` (`32.40%`) on `qa_rc`**, and `-11.0%` generation speed (`102.5` vs `115.1 tok/s`).
- **Mechanism (token starvation vs reasoning capacity) and ensemble note.** Paying `-24.0%` fewer tokens (`449.23M` vs `591.43M`) regressed all 6/6 KE2 categories vs `mlp384`, most sharply in token-exposure-sensitive `nonstem_qa` (`+1.48%` sel / `+2.32%` res) and `gen_qa` (`+1.24% / +1.46%`), plus `code` (`+0.78% / +0.63%`) and Paloma `text` (`+0.37% / +0.39%`). Meanwhile reasoning-heavy `stem_qa` (`+0.19% / +0.08%`) and `math` (`+0.15% / +0.17%`) nearly broke even despite `-24%` fewer tokens, confirming higher per-token capacity. In ensembles, `mlp384 + mlp768` gained `+1.21%` selection / `+1.17%` reserve over `mlp384` (`+2.01% / +2.03%` over `base`), and the 3-way `base + mlp384 + mlp768` reached **`+2.37%` selection / `+2.39%` reserve** over `base`.

## 4-hour narrower/wider pair-table ablation (`--pair-scale 4`, `flat4x`) on 16 vCPU (`2026-12-19`)

Run on a 16-vCPU `30 GiB` RAM AVX2 Linux host to test trading per-table pair-embedding width for 4x more prime-sized rows plus a learned dense projection back to `n_embd` (`pair_dim = 96 -> 24`, `pair_buckets = (1049387, 1052419, 1056521, 1058059)`, `pairs_proj: 96 -> 384`, preserving total sparse table size at `101.19M` parameters). Both arms ran back-to-back as a single-variable 4-hour control with identical data and hyperparameters (`hybrid-pairs` `w384-l10`, `mlp_hidden = 384`, `v2x16k`, original 24-slot mix, pure-code 8B `f=6` `compact-v2` COUNT table, `--processes 8`, `OMP=16`, `--rate 0.25 --decay-over 4 --until 4 --eval-at 4 --average 0.998 --count-table-mmap --count-output`).

### Training, compute, and standalone `score.py` results (`selection-05cd62cea5a690b1`, `context = 2048`)

| arm | `pair_dim` | dense / sparse params | steps (4h) | tokens | avg `tok/s` | peak RSS | `qa_bpb` (plain / `+IC`) | `math_bpb` (plain / `+IC`) | `code_bpb` (plain / `+IC`) | `val_bpb` (plain / `+IC`) | `qa_rc` (plain / `+IC`) |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|
| `base` (`--pair-scale 1`) | 96 | 51.80M / 101.19M | 9,550 | 156.47M | 10,866 | 5,226 MiB | **1.7652 / 1.7537** | 1.0782 / 1.0769 | 1.0650 / 1.0654 | 1.1525 / 1.1511 | **32.22% / 32.74%** |
| `flat4x` (`--pair-scale 4`) | 24 | 51.83M / 101.19M | **10,639** | **174.31M** (+11.40%) | **12,105** | **5,183 MiB** (-43 MiB) | 1.7785 / 1.7673 | **1.0744 / 1.0730** | **1.0448 / 1.0452** | **1.1475 / 1.1462** | 31.91% / 32.28% |

### Paired `knowledge-en-part-2` (`mixing.py models`, selection and `--reserve`)

| split | model | `qa_bpb` (`stem / nonstem / gen`) | `math_bpb` | `code_bpb` | Paloma `text` | KE2 vs `base` (same mode) |
|---|---|---|---|---|---|---:|
| Selection | `base` (alone) | 1.7652 (1.9059 / 1.7361 / 1.4519) | 1.0782 | 1.0650 | 1.3407 | base |
| Selection | `flat4x` (alone) | 1.7785 (1.9276 / 1.7380 / 1.4766) | 1.0744 | 1.0448 | 1.3369 | +0.075% |
| Selection | `base` (cached) | 1.7544 (1.8988 / 1.7290 / 1.4311) | 1.0766 | 1.0499 | 1.3332 | base |
| Selection | `flat4x` (cached) | 1.7657 (1.9206 / 1.7295 / 1.4477) | 1.0726 | 1.0385 | 1.3295 | +0.051% |
| Selection | `base + flat4x` (cached) | 1.7414 (1.8926 / 1.7084 / 1.4213) | 1.0554 | 1.0236 | 1.3168 | +1.28% |
| Reserve | `base` (alone) | 1.7608 (1.8883 / 1.7311 / 1.4600) | 1.0755 | 1.0775 | 1.3425 | base |
| Reserve | `flat4x` (alone) | 1.7757 (1.9232 / 1.7298 / 1.4733) | 1.0708 | 1.0531 | 1.3385 | +0.154% |
| Reserve | `base` (cached) | 1.7520 (1.8836 / 1.7258 / 1.4398) | 1.0738 | 1.0622 | 1.3346 | base |
| Reserve | `flat4x` (cached) | 1.7676 (1.9191 / 1.7251 / 1.4533) | 1.0688 | 1.0461 | 1.3308 | +0.061% |
| Reserve | `base + flat4x` (cached) | 1.7387 (1.8800 / 1.7031 / 1.4295) | 1.0523 | 1.0318 | 1.3181 | +1.33% |

### Closed-loop generation (`generation_check.py`, `T=1.0`, 20 Paloma prefixes, 256 tokens)

- `base`: `human_bpb 1.3500`, `self_bpb 1.5812` (`self_vs_human 1.1712`), `zlib_ratio 1.1074` (`min 0.9111`, 0 loops), `eos_rate 0.10`, `71.99 tok/s`, peak RSS `4,281 MiB`, `non_finite_steps = 0`.
- `flat4x`: `human_bpb 1.3483`, `self_bpb 1.4676` (`self_vs_human 1.0884`), `zlib_ratio 1.1080` (`min 0.9743`, 0 loops), `eos_rate 0.05`, `73.05 tok/s`, peak RSS `4,331 MiB`, `non_finite_steps = 0`.

### Takeaways

- **Rejected and removed from `main` (reproducible at commit `b323d47`).** Despite reading **`+11.40%` more tokens** in 4 hours and slashing `code` BPB (`-1.90%` selection / `-2.26%` reserve alone), `math` (`-0.35% / -0.44%`), `text` (`-0.29% / -0.30%`), and `val_bpb` (`-0.43%`), aggregate KE2 barely moved (`+0.075%` alone / `+0.051%` cached selection; `+0.154%` / `+0.061%` reserve) because every QA metric regressed on both splits: `stem_qa` **`+1.14%` selection / `+1.85%` reserve** (`+1.15% / +1.89%` cached), `gen_qa` **`+1.70% / +0.91%`**, `qa_bpb` `+0.75% / +0.78%`, and 4-choice `qa_rc` **`-0.31 pp` plain / `-0.46 pp` `+IC`**.
- **Mechanism and profiling takeaway.** Compressing the pair features through a 96-dim projection bottleneck (`4 × 24 -> 384`) while spreading updates across 4x more rows reduces syntactic bigram collisions (strongly helping code) but hurts lower-frequency QA knowledge capacity enough to erase almost the entire `+11.40%` throughput advantage per token. Subsequent direct per-phase micro-profiling ([update-speed.md](update-speed.md)) measured parent-side sparse-gradient coalescing plus `SparseAdam` at only `2.04%` of `--processes 8` step time, confirming that the `+11.40%` wall-clock gain came primarily from worker forward/backward work at `pair_dim = 24`.
