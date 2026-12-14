# Alpha-normalized code memory (`alpha_table.py`, `native/alpha_memory.c`)

Run on 2026-12-13 and 2026-12-14. Evaluates byte-level Move-To-Front (MTF) alpha-normalized identifier memory plus a zero-RAM local BPE prefix trie on frozen 16-hour `w384-l10` `v2x16k` checkpoints, records mainline integration and end-to-end verification, documents the `common-pile` Markdown-only sampling bug fixed along the way, and archives the negative result for 128 MiB non-adjacent concept-pair memory.

## 1. Design

Standard surface n-gram tables (`COUNT`) fail to generalize across renamed variables and function names. Alpha memory normalizes identifiers into causal MTF recency slots before table lookup, then maps predictions back to concrete tokens in the current document.

1. **Byte-level causal MTF normalization (`native/alpha_memory.c`)**: restores raw UTF-8 bytes from the `v2x16k` vocabulary (`16,384` tokens), identifies non-keyword identifier runs using a compile-time checked 2,048-slot open-addressing table (`_Static_assert` enforces power-of-two size and `>= 3x` headroom over 500 unique excluded and binder words), and folds multi-token identifiers into single alpha symbols (`16` bare slots, `16` space-prefixed slots, and `VAR_SLOT_NEW`).
2. **Disjoint two-pathway inverse projection**:
   - **Pathway 1 (channels 0..4, alpha 1..5-gram table)**: at identifier boundaries, maps each predicted MTF slot back to the first BPE token of the identifier currently bound to that slot (applying `strip_space` or `add_space` tables when needed). Each table row is 32 bytes (top-8 quantized continuations).
   - **Pathway 2 (channels 5..6, 0 MiB local BPE prefix trie)**: inside a multi-token identifier, predicts continuations exclusively from identifiers already seen in the current document (`ALPHA_CH_TRIE_UNAMBIG` and `ALPHA_CH_TRIE_AMBIG`). Pathway 1 and Pathway 2 never overlap, so total sparse probability mass stays strictly `<= 1.0`.
3. **Causal per-document online log-odds hedge**: static code-fitted weights hurt math BPB by `+1.00%` to `+1.27%`. Mainline integration wraps any checkpoint in `AlphaMemoryPredictor` (post-hoc wrapper, zero training required) with a per-document causal log-odds gate (`prior=0.1`, `rate=2.0`, logit clamped to `[-6.0, 6.0]`). The gate starts conservative, ramps up only when the alpha channels beat the base model on earlier tokens in the same document, and turns off automatically on prose and math.

CLI entry points:

```bash
python alpha_table.py build data-v2x16k --sources common-pile --tokens 52000000 --max-mb 128 --out runs/alpha-128m
python alpha_table.py info runs/alpha-128m
python score.py runs/<run>/points/<pt> --data data-v2x16k --model-alone --alpha-table runs/alpha-128m
python write.py runs/<run>/points/<pt> --data data-v2x16k --alpha-table runs/alpha-128m "..."
```

## 2. Zero-training 10-arm equal-RAM benchmark (2026-12-13)

Before mainline integration, we built surface (`Surface`), skip-1 (`Skip1`), and alpha (`Alpha`) tables on the exact same 52,043,802 overlap-filtered, deduplicated tokens from 13 languages (`C`, `C++`, `C#`, `Go`, `Java`, `JavaScript`, `PHP`, `Python`, `Ruby`, `Rust`, `Shell`, `Swift`, `TypeScript`; 4M tokens per language from `common-pile/stackv2_edu_filtered` shards `0018..0094`). All arms matched strict byte budgets (`128.000 MiB = 4,194,304` rows; `64.000 MiB = 2,097,152` rows). Mixing weights were fit only on 260 held-out tuning files (20 per language, 167,685 tokens) and evaluated zero-shot on OLMES code (19 tasks, 1,900 questions), renamed OLMES code (98.4% rename coverage), 390 long repository files (30 per language, 240,132 tokens) plus renamed copies (98.2% coverage), and OLMES math (7 tasks, 169,132 tokens).

### Hit rates and lookup speed (128 MiB tables, single-thread C)

| Table | Eval set | Speed | 1..5-gram hit rates (`+Trie` for alpha) |
|---|---|---:|---|
| `surface_128m` | `olmes_code_orig` | `1.12 us/tok` | `[100.0%, 91.5%, 62.1%, 35.9%, 20.4%]` |
| `surface_128m` | `olmes_code_renamed` | `1.02 us/tok` | `[100.0%, 91.0%, 44.4%, 18.6%, 9.5%]` |
| `alpha_128m` | `olmes_code_orig` | `1.71 us/tok` | `[100.0%, 97.0%, 85.4%, 65.2%, 47.4%] + [5.2%, 0.8%]` |
| `alpha_128m` | `olmes_code_renamed` | `1.51 us/tok` | `[100.0%, 98.0%, 87.9%, 65.6%, 46.8%] + [28.9%, 0.1%]` |

Renaming identifiers halved `surface_128m` 4-gram and 5-gram hit rates (`35.9% / 20.4%` down to `18.6% / 9.5%`) while `alpha_128m` stayed invariant (`65.2% / 47.4%` vs `65.6% / 46.8%`). Unit checks verified exact causality (`0.0` future-perturbation diff), full-vocabulary probability normalization error `2.22e-16` (`4.44e-16` post-mix), zero overlap between Pathway 1 and Pathway 2, and 100% rename invariance on Python, C, and Rust snippets.

### Model A: frozen 16h `base-native` (`w384-l10`, `v2x16k`, no COUNT)

| Arm (static code weights) | RAM | `code_orig` (vs N / vs S128+T) | `code_ren` (vs N / retention) | `long_orig` (vs N / vs S128+T) | `long_ren` (vs N / retention) | `math_orig` (vs N) |
|---|---:|---:|---:|---:|---:|---:|
| `Neural_only` | 0M | `1.32310` (`+0.00%` / `+1.43%`) | `1.66343` (`+0.00%` / -) | `1.13945` (`+0.00%` / `+9.50%`) | `1.31477` (`+0.00%` / -) | `1.12329` (`+0.00%`) |
| `LocalPrefixTrie_only` | 0M | `1.32167` (`-0.11%` / `+1.32%`) | `1.63095` (`-1.95%` / -) | `1.13732` (`-0.19%` / `+9.30%`) | `1.30438` (`-0.79%` / -) | `1.12369` (`+0.04%`) |
| `Surface_128m` | 128M | `1.30657` (`-1.25%` / `+0.16%`) | `1.66929` (`+0.35%` / `-28.2%`) | `1.04253` (`-8.51%` / `+0.19%`) | `1.24483` (`-5.32%` / `62.5%`) | `1.14516` (`+1.95%`) |
| `Skip1_128m` | 128M | `1.31782` (`-0.40%` / `+1.02%`) | `1.68643` (`+1.38%` / `-346.7%`) | `1.06552` (`-6.49%` / `+2.40%`) | `1.26933` (`-3.46%` / `53.3%`) | `1.15024` (`+2.40%`) |
| `Surface_128m+Trie_0m` | 128M | `1.30449` (`-1.41%` / `0.00%`) | `1.64143` (`-1.32%` / `94.0%`) | `1.04056` (`-8.68%` / `0.00%`) | `1.23577` (`-6.01%` / `69.2%`) | `1.14507` (`+1.94%`) |
| `Alpha_noTrie_128m` | 128M | `1.29041` (`-2.47%` / `-1.08%`) | `1.65043` (`-0.78%` / `31.6%`) | `1.07491` (`-5.66%` / `+3.30%`) | `1.26568` (`-3.73%` / `65.9%`) | `1.13709` (`+1.23%`) |
| **`Alpha_full_128m`** | **128M** | **`1.28833`** (`-2.63%` / **`-1.24%`**) | **`1.61622`** (`-2.84%` / **`108.0%`**) | `1.07257` (`-5.87%` / `+3.08%`) | `1.25466` (`-4.57%` / `77.9%`) | `1.13753` (`+1.27%`) |
| **`Surface_64m+Alpha_full_64m`** | **128M** | `1.29295` (`-2.28%` / `-0.88%`) | `1.62400` (`-2.37%` / `104.0%`) | **`1.03682`** (`-9.01%` / **`-0.36%`**) | **`1.22960`** (`-6.48%` / `71.9%`) | `1.14327` (`+1.78%`) |

### Model B: frozen 16h `count-out-decoupled` (`w384-l10`, `v2x16k`, 200M COUNT + decoupled `--count-output`)

| Arm (static code weights) | RAM | `code_orig` (vs N / vs S128+T) | `code_ren` (vs N / retention) | `long_orig` (vs N / vs S128+T) | `long_ren` (vs N / retention) | `math_orig` (vs N) |
|---|---:|---:|---:|---:|---:|---:|
| `Neural_only` (+200M COUNT) | 0M | `1.26888` (`+0.00%` / `+0.32%`) | `1.64237` (`+0.00%` / -) | `1.07944` (`+0.00%` / `+5.86%`) | `1.26695` (`+0.00%` / -) | `1.09952` (`+0.00%`) |
| `LocalPrefixTrie_only` | 0M | `1.26809` (`-0.06%` / `+0.26%`) | `1.61579` (`-1.62%` / -) | `1.07768` (`-0.16%` / `+5.69%`) | `1.25676` (`-0.80%` / -) | `1.09978` (`+0.02%`) |
| `Surface_128m` | 128M | `1.26588` (`-0.24%` / `+0.08%`) | `1.64897` (`+0.40%` / `-170.1%`) | `1.02152` (`-5.37%` / `+0.18%`) | `1.22559` (`-3.26%` / `60.8%`) | `1.11574` (`+1.48%`) |
| `Skip1_128m` | 128M | `1.26851` (`-0.03%` / `+0.29%`) | `1.65835` (`+0.97%` / `-3346%`) | `1.03674` (`-3.96%` / `+1.67%`) | `1.24242` (`-1.94%` / `48.9%`) | `1.11742` (`+1.63%`) |
| `Surface_128m+Trie_0m` | 128M | `1.26484` (`-0.32%` / `0.00%`) | `1.62196` (`-1.24%` / `390.3%`) | `1.01968` (`-5.54%` / `0.00%`) | `1.21523` (`-4.08%` / `73.7%`) | `1.11594` (`+1.49%`) |
| `Alpha_noTrie_128m` | 128M | `1.24583` (`-1.82%` / `-1.50%`) | `1.62692` (`-0.94%` / `51.8%`) | `1.03428` (`-4.18%` / `+1.43%`) | `1.23093` (`-2.84%` / `68.0%`) | `1.11014` (`+0.97%`) |
| **`Alpha_full_128m`** | **128M** | **`1.24459`** (`-1.91%` / **`-1.60%`**) | **`1.59855`** (`-2.67%` / **`139.4%`**) | `1.03236` (`-4.36%` / `+1.24%`) | `1.22007` (`-3.70%` / `84.8%`) | `1.11046` (`+1.00%`) |
| **`Surface_64m+Alpha_full_64m`** | **128M** | `1.25275` (`-1.27%` / `-0.96%`) | `1.60267` (`-2.42%` / `190.2%`) | **`1.01467`** (`-6.00%` / **`-0.49%`**) | **`1.20746`** (`-4.70%` / `78.2%`) | `1.11464` (`+1.38%`) |

Key benchmark findings:

- **Orthogonality with built-in COUNT**: on `count-out-decoupled`, extra `Surface_128m` moved OLMES `code_bpb` by only `-0.24%`, whereas `Alpha_full_128m` added `-1.91%` (`-1.68%` vs `Surface_128m`, `-1.60%` vs `Surface_128m+Trie_0m`).
- **Not driven by the prefix trie alone**: `LocalPrefixTrie_only` gave only `-0.11% / -0.06%` on `code_orig`. `Alpha_noTrie_128m` alone beat `Surface_128m+Trie_0m` by `-1.08% / -1.50%`.
- **Equal-RAM Pareto dominance**: splitting 128 MiB into `Surface_64m + Alpha_full_64m` strictly beat `Surface_128m` and `Surface_128m+Trie_0m` across all four code metrics on both checkpoints.
- **Skip-1 wildcards fail**: `Skip1_128m` lost to `Surface_128m` on every metric and degraded under renaming (`+1.38% / +0.97%`). Identity binding via MTF slots is required to share high-order context without losing variable identity.

## 3. Mainline integration and frozen 16h end-to-end verification (2026-12-14)

Alpha memory was integrated into `native/alpha_memory.c`, `native/build.sh`, `native.py` (`6b351e6`), `alpha_table.py`, `score.py`, `write.py`, and `tests/test_alpha_table.py` (`4d822a9`). The full test suite passed (`502 passed, 2 skipped, 0 failed`).

### Full 4-suite `score.py` on frozen 16h checkpoints (default online hedge `prior=0.1, rate=2.0`)

Three frozen 16-hour checkpoints were scored end-to-end with `score.py <point> --data data-v2x16k --model-alone --alpha-table alpha_128m` across all 109 tasks (`selection-05cd62cea5a690b1`, `context=2048`):

| Checkpoint | Mode | `qa_bpb` | `math_bpb` | `code_bpb` | `val_bpb` | Worst task of 109 |
|---|---|---:|---:|---:|---:|---|
| `scale-16h-base-native` | Baseline | `1.866515` | `1.123286` | `1.323096` | `1.236683` | - |
| `scale-16h-base-native` | `+ alpha_128m` | `1.866334` (`-0.010%`) | `1.123504` (`+0.019%`) | **`1.290903`** (**`-2.433%`**) | `1.236872` (`+0.015%`) | `basic_skills_arithmetic` (`+0.135%`) |
| `scale-16h-count-out-decoupled` | Baseline | `1.811187` | `1.099519` | `1.268881` | `1.208107` | - |
| `scale-16h-count-out-decoupled` | `+ alpha_128m` | `1.811131` (`-0.003%`) | `1.099667` (`+0.013%`) | **`1.245701`** (**`-1.827%`**) | `1.208319` (`+0.017%`) | `basic_skills_arithmetic` (`+0.147%`) |
| `scale-16h-r2-count3b-f6-compact` | Baseline | `1.786095` | `1.078934` | `1.207901` | `1.157469` | - |
| `scale-16h-r2-count3b-f6-compact` | `+ alpha_128m` | `1.786208` (`+0.006%`) | `1.079065` (`+0.012%`) | **`1.191469`** (**`-1.360%`**) | `1.157701` (`+0.020%`) | `basic_skills_arithmetic` (`+0.145%`) |

Per-task highlights on `count-out-decoupled` (`base-native` in parentheses): `mt_mbpp_v2fix:bash` `-7.157%` (`-7.742%`), `rust` `-5.577%` (`-7.333%`), `swift` `-3.701%` (`-5.021%`), `ruby` `-3.240%` (`-3.883%`), `typescript` `-2.983%` (`-3.361%`), `codex_humaneval:3shot` `-2.654%` (`-3.575%`), `go` `-2.489%` (`-3.230%`), `cpp` `-2.370%` (`-3.805%`), `basic_skills_coding` `-2.282%` (`-3.206%`), `javascript` `-2.080%`.

On the stronger 16-hour `3B-f6` checkpoint (`scale-16h-r2-count3b-f6-compact`), `+ alpha_128m` still cut `code_bpb` by `-1.360%` at `+3.0%` eval time (`704.9 s` to `726.0 s`) and `+2 MiB` `write.py` peak RSS (`1,642 MiB` to `1,644 MiB`). Top code gains were `mt_mbpp_v2fix:bash` `-5.023%`, `rust` `-3.851%`, `typescript` `-2.415%`, `ruby` `-2.370%`, `codex_humaneval:3shot` `-2.072%`, `swift` `-2.031%`, `cpp` `-1.829%`, `basic_skills_coding` `-1.392%`, and `go` `-1.383%`. On canonical `knowledge-en-part-2` via `mixing.predict_again` (`21.9 s` for all `9,647,714` positions, matching `score.py` to `<= 1.21e-9` BPB), `+ alpha_128m` added `+0.13%` alone and `+0.10%` own-cached over `3B-f6`. That narrowed the gap to 128-hour `w384l10` to `-0.55%` alone, `-0.54%` own-cached, and `-0.38%` paired with `w384l10`'s caches, where `code_bpb` reached `1.1843` versus `1.1993` (`-1.25%`; full tables in [count-table.md](count-table.md)).

Compared with static code weights in Section 2, the causal online log-odds hedge retained `92.6%` (`base-native`) and `95.4%` (`count-out-decoupled`) of the full `code_bpb` gain while cutting `math_bpb` regression by `65x` (`+1.27% -> +0.019%`) and `74x` (`+1.00% -> +0.013%`). No task out of 109 regressed by more than `+0.15%`.

### `write.py` parity, non-code suppression, and 5-round A/B throughput

Verified on `scale-16h-count-out-decoupled` + `alpha_128m` (2 threads on a shared 8-vCPU server, `errors=0`, 1 warmup + 5 interleaved A/B/C rounds, 146-token code prompt + 64-token decode):

- **Cached vs `--recompute` full-vocab parity (16 greedy steps)**: `16/16` exact token match across all four combinations (`online_r2` and `static_r0` on both code and math prose). Max full-vocabulary log-probability difference was `3.242e-05` (code) and `3.052e-05` (prose).
- **Live non-code suppression**: on the 146-token Python merge prompt, online alpha produced mean log-prob shift `0.2572` (max `12.5403`) and fixed a broken base-model completion (`return merged_items[left_idx] = ...` -> `return merged_items`). On a 61-token math prose prompt, mean log-prob shift dropped to `0.0238` (`10.8x` suppression).
- **End-to-end latency and profiler breakdown**:
  - `base`: median `1.8140s` (`35.28 gen tok/s`, range `1.6689-1.9667s`).
  - `alpha_static` (`prior=0.1, rate=0.0`): median `1.7645s` (`36.27 gen tok/s`, range `1.7245-1.8639s`, `-2.73%`, no measurable difference).
  - `alpha_online` (`prior=0.1, rate=2.0`): median `2.1696s` (`29.50 gen tok/s`, range `2.0165-2.2818s`, `+19.60%` / `+355.6ms`).
  - Limiter: `alpha_step_mix` itself cost `58.2ms` total (`27.7ms` prefill = `0.19 ms/tok`, `30.5ms` decode = `0.48 ms/tok`, `4.3%` of decode). The extra `+355ms` came from `model.step(logits=True)` evaluating the full 16k `HierarchicalHead` during 145-token prefill to supply `base_logp[following]` for the online hedge. A target-only prefill fast path (matching `AlphaMemoryPredictor.forward`) would recover nearly all of that `+19.6%`.

### Target-only prefill fast path for online `write.py` (2026-12-14)

To remove the full-vocab prefill bottleneck identified above, we added a target-only single-step fast path across `GPT.step(..., logits=False, target=...)` (`gpt.py`), single-position COUNT target mixing (`normalize_count_probs_and_features_step` and `mix_count_target_logprob_step` in `count_table.py`), a native C target-only alpha hedge kernel (`alpha_stream_step_target_v1` in `native/alpha_memory.c` with cached `AlphaStreamHandle` ctypes bindings in `native.py`), and `write.Reader` prefill dispatch (`write.py`, also shared with online `--in-context-cache`). During prompt prefill (`need_logits=False`, `following >= 0`), the model now computes only the exact scalar log-probability of the single following token instead of projecting all 16,384 vocabulary logits.

Verified via 1 warmup + 5 interleaved 4-arm A/B/C/D rounds on frozen 16-hour checkpoints (`64` greedy decode tokens, `errors=0`, short `220`-token and long `947`-token code prompts on an 8-vCPU AVX2 Linux host):

- **Exact parity**: `64/64` exact greedy token match against the full-vocab prefill path across all 6 configurations (max abs log-prob diff `9.54e-07` to `3.81e-06`), and `16/16` exact greedy token match against `--recompute` (max abs log-prob diff `2.29e-05` to `3.43e-05`).
- **Prefill and end-to-end latency (median of 5 interleaved rounds)**:

| Checkpoint / threads | Prompt | `base` prefill | `alpha_online` old prefill | `alpha_online` new prefill | Prefill speedup (saved) | New prefill vs `base` | New total vs `base` |
|---|---|---:|---:|---:|---:|---:|---:|
| `count-out-decoupled` / 4T | 220 tok | `958.3 ms` | `1,302.4 ms` (`+35.9%`) | **`1,068.0 ms`** | **`1.220x`** (`-234 ms`) | `+11.45%` | `+9.65%` (was `+27.52%`) |
| `count-out-decoupled` / 4T | 947 tok | `4,685.7 ms` | `6,506.4 ms` (`+38.9%`) | **`5,341.9 ms`** | **`1.218x`** (`-1,164 ms`) | `+14.01%` | `+13.15%` (was `+35.76%`) |
| `count-out-decoupled` / 2T | 220 tok | `1,207.2 ms` | `1,705.6 ms` (`+41.3%`) | **`1,320.3 ms`** | **`1.292x`** (`-385 ms`) | `+9.37%` | `+5.90%` (was `+29.70%`) |
| `count-out-decoupled` / 2T | 947 tok | `4,747.4 ms` | `6,867.6 ms` (`+44.7%`) | **`5,103.6 ms`** | **`1.346x`** (`-1,764 ms`) | `+7.50%` | `+6.76%` (was `+41.02%`) |
| `base-native` / 4T | 220 tok | `959.1 ms` | `1,184.0 ms` (`+23.5%`) | **`993.3 ms`** | **`1.192x`** (`-191 ms`) | `+3.57%` | `+2.34%` (was `+16.45%`) |
| `base-native` / 4T | 947 tok | `4,029.5 ms` | `5,080.3 ms` (`+26.1%`) | **`4,186.9 ms`** | **`1.213x`** (`-893 ms`) | `+3.91%` | `+3.40%` (was `+23.89%`) |

On `base-native`, online alpha prefill overhead dropped from `+26.1%` to `+3.9%` (`+3.4%` end-to-end). On `count-out-decoupled`, the remaining `+7.5%` to `+14.0%` vs `base` comes from the per-token COUNT table lookup required to score `following` during prefill; at 2 threads on the 947-token prompt, total overhead fell from `+41.0%` to `+6.8%`.

### `alpha_table.py build` real-corpus smoke test

Building from 200,000 raw tokens of `data-v2x16k/common-pile` (171 interleaved multi-language documents) compressed to 172,019 alpha symbols (`14.0%` compression) and produced an exact `1.0 MiB` table (`32,768` rows at `32 B/row`, row counts `[2604, 5568, 8646, 8614, 7336]`, order-1 coverage `96.8%`, order-5 coverage `35.3%`, full entropy `0.883 bits`).

## 4. Related fix: `common-pile` 100% Markdown sampling bug (`6e2ec9b`, `e3e24c3`)

During E2 corpus inspection, we found that `sources.py` defined `"common-pile"` (`common-pile/stackv2_edu_filtered`) without listing `"common-pile"` in `COMMON_PILE_TEXT`. Because `select()` only spreads shard selection evenly for sources in `COMMON_PILE_TEXT`, it selected files sequentially starting from `stack-edu-0000.json.gz`. In `stackv2_edu_filtered`, shards `0000` through `0017` are entirely Markdown, while code languages begin at `0018`.

Inspecting the manifest of the existing 200M `COUNT` table (`count-v2x16k-200m`) confirmed that all `52,173,914` tokens allocated to `common-pile` (`26.1%` of the table) came from Markdown shards, with `0` real programming code tokens. Inspecting the 4-vCPU training server's `data-v2x16k/common-pile` directory (`stack-edu-0000.json.gz` through `stack-edu-0002.json.gz`) also confirmed `2,000/2,000` sampled documents in each shard were Markdown, so `count-v2x16k-3b-f6-compact` (`593.2M` `common-pile` tokens) and the 16-hour `3B-f6` training run likewise saw zero real programming code from `common-pile`.

Commit `6e2ec9b` added failing reproduction tests for shard selection and interleaving, and commit `e3e24c3` added `"common-pile"` to `COMMON_PILE_TEXT` in `sources.py` (20 tests passing). Any future `common-pile` download and `COUNT` rebuild will draw evenly across languages and interleave shards round-robin.

## 5. Pruned exploration: 128 MiB non-adjacent concept-pair memory (E2b, NO-GO)

Inspired by arXiv:2611.22055, we also tested whether a zero-training 128 MiB non-adjacent concept-pair associative memory (`ConceptPair_124m` $T[a,b \to y]$ + `ConceptA_4m` $A[a \to y]$, 128.00 MiB total) could improve factual QA over equal-RAM adjacent n-gram `LocalCOUNT_128m` (121.35 MiB) and a 0 MiB in-context `SelfConceptCache_0m`. All tables shared the exact same 100,000,000 overlap-filtered tokens (`fineweb-edu` 45M, `wikipedia` 25M, `pes2o` 15M, `stackexchange` 15M) on `v2x16k`.

- **Linear mixture (542 aliases, 9.65M positions, strict EVEN-fit / ODD-holdout)**: `ConceptFull_128m_gated` moved `qa_bpb` by only `-0.056%` (`base-native`) and `-0.061%` (`count-out-decoupled`), missing the `-0.30%` gate by more than `5x` and losing to both 0 MiB `SelfConceptCache_0m_gated` (`-0.446% / -0.458%`) and `LocalCOUNT_128m` (`-0.676% / -0.091%`). On official `mixing.online_mixer(0.3)` with continuous caches (5/10/20), `ConceptFull_128m` added `+0.009% / +0.004%`.
- **Exact log-linear softmax tilting (12 STEM QA tasks, 1,200 questions, EVEN-fit / ODD-holdout, norm error `<= 1.30e-14`)**: removing linear-mixture syntax dilution allowed `LocalCOUNT_64m + ConceptFull_64m` (128 MiB) to beat `LocalCOUNT_128m` by `-0.213% / -0.305%` on ODD `qa_bpb`. Ablation showed nearly `100%` of that orthogonal gain came from the 4.45 MiB single-concept matrix `ConceptA_4m` (`-0.228% / -0.308%` vs neural). Adding the 123.55 MiB pairwise tensor `T` changed ODD `qa_bpb` by `+0.002% / +0.010%` and failed to improve 4-choice `qa_rc` (`+0.00 pp / -0.50 pp`).
- **Root cause**: quadratic pair sparsity left only `3,701,379` of `45,661,002` co-occurring pairs (`8.1%`, count `>= 105`) inside 128 MiB. Surviving entries act as topical priors (for example boosting both `carbon dioxide` and distractor `oxygen` given `photosynthesis`), lowering language BPB without separating factual answers from same-topic distractors.
- **Decision**: prune 128 MiB pairwise `T`. Record two lightweight follow-up candidates at lower priority: `ConceptA_4m` (4.45 MiB log-linear logit tilting, `-0.31%` STEM `qa_bpb` orthogonal to 200M COUNT) and `SelfConceptCache_0m_gated` (0 MiB syntax-gated in-context content cache, `+0.055% / +0.050%` on `online_mixer`).
