// Batched software-prefetched lookup kernel for precomputed COUNT n-gram tables (count_table.py).
// Computes the exact 64-bit wraparound polynomial history keys shared with NumPy and PyTorch, respects BOS document
// boundaries (a history may start with BOS at its oldest token and holds no internal BOS), and probes each order's
// sorted key array in batches with __builtin_prefetch so DRAM latency overlaps across queries.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define COUNT_PRIME    UINT64_C(0x9E3779B97F4A7C15)
#define COUNT_MIX      UINT64_C(0xC2B2AE3D27D4EB4F)
#define COUNT_KEY_MASK (~UINT64_C(0xFFFF))
#define COUNT_BATCH    32

static inline int64_t count_mix(uint64_t h) {
    h *= COUNT_MIX;
    h ^= (h >> 29);
    h *= COUNT_PRIME;
    return (int64_t)(h & COUNT_KEY_MASK);
}

// Lower-bound binary search for `count` queries in lockstep against sorted `table[0..n)`, prefetching each step's
// probes and each hit's candidate row before reading them.
static void flush_batch(
    const int64_t *table,
    int64_t n,
    const uint16_t *tok_tab,
    const uint8_t *score_tab,
    const float *levels,
    float denom,
    int scale_by_orders,
    int k,
    int count,
    const int64_t *qkey,
    const int64_t *qpos,
    int64_t *out_tokens,
    float *out_weights
) {
    int64_t lo[COUNT_BATCH];
    for (int q = 0; q < count; q++) {
        lo[q] = 0;
    }
    int64_t len = n;
    while (len > 1) {
        int64_t half = len >> 1;
        for (int q = 0; q < count; q++) {
            __builtin_prefetch(&table[lo[q] + half], 0, 3);
        }
        for (int q = 0; q < count; q++) {
            int64_t mid = lo[q] + half;
            lo[q] = (table[mid] < qkey[q]) ? mid : lo[q];
        }
        len -= half;
    }
    for (int q = 0; q < count; q++) {
        __builtin_prefetch(&table[lo[q]], 0, 3);
    }
    int hit[COUNT_BATCH];
    for (int q = 0; q < count; q++) {
        int64_t p = lo[q];
        if (table[p] < qkey[q]) {
            p++;
        }
        lo[q] = p;
        hit[q] = (p < n && table[p] == qkey[q]);
        if (hit[q]) {
            __builtin_prefetch(&tok_tab[p * k], 0, 3);
            __builtin_prefetch(&score_tab[p * k], 0, 3);
        }
    }
    for (int q = 0; q < count; q++) {
        if (!hit[q]) {
            continue;
        }
        int64_t p = lo[q];
        const uint16_t *src_tok = tok_tab + p * k;
        const uint8_t *src_sc = score_tab + p * k;
        int64_t *dst_tok = out_tokens + qpos[q];
        float *dst_wt = out_weights + qpos[q];
        if (scale_by_orders) {
            for (int j = 0; j < k; j++) {
                dst_tok[j] = (int64_t)src_tok[j];
                dst_wt[j] = levels[src_sc[j]] / denom;
            }
        } else {
            for (int j = 0; j < k; j++) {
                dst_tok[j] = (int64_t)src_tok[j];
                dst_wt[j] = levels[src_sc[j]];
            }
        }
    }
}

static void count_lookup_impl(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const int64_t *const *keys,
    const int64_t *lengths,
    const uint16_t *const *tokens,
    const uint8_t *const *scores,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int scale_by_orders,
    int last_only,
    int64_t *out_tokens,
    float *out_weights
) {
    if (B <= 0 || T <= 0 || k <= 0 || num_orders < 0) {
        return;
    }
    int total_orders = num_orders + 1;
    float denom = (float)total_orders;
    int64_t stride = (int64_t)total_orders * k;
    int64_t n_pos = last_only ? (int64_t)B : ((int64_t)B * T);

    // Populate position 0 with order-0 candidates and zeros for orders 1..num_orders, then stamp all positions.
    if (scale_by_orders) {
        for (int j = 0; j < k; j++) {
            out_tokens[j] = (int64_t)tokens0[j];
            out_weights[j] = levels[scores0[j]] / denom;
        }
    } else {
        for (int j = 0; j < k; j++) {
            out_tokens[j] = (int64_t)tokens0[j];
            out_weights[j] = levels[scores0[j]];
        }
    }
    if (num_orders > 0) {
        size_t rest = (size_t)((int64_t)num_orders * k);
        memset(out_tokens + k, 0, rest * sizeof(int64_t));
        memset(out_weights + k, 0, rest * sizeof(float));
    }
    for (int64_t pos = 1; pos < n_pos; pos++) {
        memcpy(out_tokens + pos * stride, out_tokens, (size_t)stride * sizeof(int64_t));
        memcpy(out_weights + pos * stride, out_weights, (size_t)stride * sizeof(float));
    }

    int64_t qkey[COUNT_BATCH];
    int64_t qpos[COUNT_BATCH];

    // Probe one order at a time so each table's upper binary-search levels stay warm in cache.
    for (int o = 0; o < num_orders; o++) {
        int L = o + 1;
        int64_t n = lengths[o];
        if (n <= 0 || L > T) {
            continue;
        }
        const int64_t *table = keys[o];
        const uint16_t *tok_tab = tokens[o];
        const uint8_t *score_tab = scores[o];
        int count = 0;
        if (last_only) {
            int t = T - 1;
            for (int b = 0; b < B; b++) {
                const int64_t *row = idx + (int64_t)b * T;
                int ok = 1;
                for (int back = 0; back < L - 1; back++) {
                    if (row[t - back] == bos) {
                        ok = 0;
                        break;
                    }
                }
                if (!ok) {
                    continue;
                }
                uint64_t h = 0;
                for (int back = 0; back < L; back++) {
                    h = h * COUNT_PRIME + ((uint64_t)row[t - back] + UINT64_C(1));
                }
                qkey[count] = count_mix(h);
                qpos[count] = (int64_t)b * stride + (int64_t)L * k;
                count++;
                if (count == COUNT_BATCH) {
                    flush_batch(table, n, tok_tab, score_tab, levels, denom, scale_by_orders, k, count,
                                qkey, qpos, out_tokens, out_weights);
                    count = 0;
                }
            }
        } else {
            for (int b = 0; b < B; b++) {
                const int64_t *row = idx + (int64_t)b * T;
                int start = 0;
                for (int t = 0; t < T; t++) {
                    if (row[t] == bos) {
                        start = t;
                    }
                    if (t - start + 1 < L) {
                        continue;
                    }
                    uint64_t h = 0;
                    for (int back = 0; back < L; back++) {
                        h = h * COUNT_PRIME + ((uint64_t)row[t - back] + UINT64_C(1));
                    }
                    qkey[count] = count_mix(h);
                    qpos[count] = ((int64_t)b * T + t) * stride + (int64_t)L * k;
                    count++;
                    if (count == COUNT_BATCH) {
                        flush_batch(table, n, tok_tab, score_tab, levels, denom, scale_by_orders, k, count,
                                    qkey, qpos, out_tokens, out_weights);
                        count = 0;
                    }
                }
            }
        }
        if (count > 0) {
            flush_batch(table, n, tok_tab, score_tab, levels, denom, scale_by_orders, k, count,
                        qkey, qpos, out_tokens, out_weights);
        }
    }
}

// Look up candidates for B rows of T tokens across order 0 (empty history) and orders 1..num_orders.
// Output buffers hold B * T * (num_orders + 1) * k entries; weights are divided by (num_orders + 1).
void count_lookup(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const int64_t *const *keys,
    const int64_t *lengths,
    const uint16_t *const *tokens,
    const uint8_t *const *scores,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_weights
) {
    count_lookup_impl(idx, B, T, bos, k, num_orders, keys, lengths, tokens, scores,
                      tokens0, scores0, levels, 1, 0, out_tokens, out_weights);
}

// Same lookup returning exact unscaled quantized conditional probabilities per order (no division by num_orders + 1).
void count_lookup_raw(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const int64_t *const *keys,
    const int64_t *lengths,
    const uint16_t *const *tokens,
    const uint8_t *const *scores,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_probs
) {
    count_lookup_impl(idx, B, T, bos, k, num_orders, keys, lengths, tokens, scores,
                      tokens0, scores0, levels, 0, 0, out_tokens, out_probs);
}

// Last-position-only lookup (output holds B * 1 * (num_orders + 1) * k entries, scaled by 1/(num_orders + 1)).
void count_lookup_last(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const int64_t *const *keys,
    const int64_t *lengths,
    const uint16_t *const *tokens,
    const uint8_t *const *scores,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_weights
) {
    count_lookup_impl(idx, B, T, bos, k, num_orders, keys, lengths, tokens, scores,
                      tokens0, scores0, levels, 1, 1, out_tokens, out_weights);
}

// Last-position-only lookup returning unscaled per-order probabilities (output holds B * 1 * (num_orders + 1) * k).
void count_lookup_raw_last(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const int64_t *const *keys,
    const int64_t *lengths,
    const uint16_t *const *tokens,
    const uint8_t *const *scores,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_probs
) {
    count_lookup_impl(idx, B, T, bos, k, num_orders, keys, lengths, tokens, scores,
                      tokens0, scores0, levels, 0, 1, out_tokens, out_probs);
}
