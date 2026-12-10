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

#define COMPACT_BLOCK_BASE_BYTES 8u
#define COMPACT_BLOCK_ROWS       56u
#define COMPACT_BLOCK_BYTES      (COMPACT_BLOCK_BASE_BYTES + COMPACT_BLOCK_ROWS)
#define COMPACT_HOT_TOKENS       63
#define COMPACT_ESCAPE_IDX       63u
#define COMPACT_MIN_BUCKET_BITS  16
#define COMPACT_MAX_BUCKET_BITS  22
#define COMPACT_MAX_K            63
#define COMPACT_EMPTY_SCORE      255u

#define COUNT_ENCODE_OK            0
#define COUNT_ENCODE_ERR_ARGS      1
#define COUNT_ENCODE_ERR_EMPTY_GAP 2
#define COUNT_ENCODE_ERR_EMPTY_TOK 3
#define COUNT_ENCODE_ERR_TOKEN_OOB 4
#define COUNT_ENCODE_ERR_ROW_LEN   5
#define COUNT_ENCODE_ERR_CAPACITY  6

static inline int64_t count_mix(uint64_t h) {
    h *= COUNT_MIX;
    h ^= (h >> 29);
    h *= COUNT_PRIME;
    return (int64_t)(h & COUNT_KEY_MASK);
}

static void init_output_order0(
    int64_t n_pos,
    int k,
    int num_orders,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    float denom,
    int scale_by_orders,
    int64_t *out_tokens,
    float *out_weights
) {
    int64_t stride = (int64_t)(num_orders + 1) * k;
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

    init_output_order0(n_pos, k, num_orders, tokens0, scores0, levels, denom, scale_by_orders,
                       out_tokens, out_weights);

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

int count_encode_chunk(
    const uint16_t *tokens,
    const uint8_t *scores,
    int64_t M,
    int k,
    int vocab,
    const int8_t *hot_rank,
    uint8_t *row_lens,
    uint8_t *out_buf,
    uint64_t out_cap,
    uint64_t *out_written
) {
    if (out_written == NULL || M < 0 || k <= 0 || k > COMPACT_MAX_K || vocab <= 0 || vocab > 65536) {
        return COUNT_ENCODE_ERR_ARGS;
    }
    if (M == 0) {
        *out_written = 0;
        return COUNT_ENCODE_OK;
    }
    if (tokens == NULL || scores == NULL || hot_rank == NULL || row_lens == NULL || (out_cap > 0 && out_buf == NULL)) {
        return COUNT_ENCODE_ERR_ARGS;
    }
    uint64_t out_pos = 0;
    for (int64_t r = 0; r < M; r++) {
        const uint16_t *rtok = tokens + r * (int64_t)k;
        const uint8_t *rsc = scores + r * (int64_t)k;
        uint8_t prev_sc = 0;
        int saw_empty = 0;
        uint64_t row_start = out_pos;
        for (int j = 0; j < k; j++) {
            uint8_t sc = rsc[j];
            uint16_t tok = rtok[j];
            if (sc == COMPACT_EMPTY_SCORE) {
                if (tok != 0) {
                    return COUNT_ENCODE_ERR_EMPTY_TOK;
                }
                saw_empty = 1;
                continue;
            }
            if (saw_empty) {
                return COUNT_ENCODE_ERR_EMPTY_GAP;
            }
            if ((int)tok >= vocab) {
                return COUNT_ENCODE_ERR_TOKEN_OOB;
            }
            int8_t rank = hot_rank[tok];
            if (rank >= COMPACT_HOT_TOKENS) {
                return COUNT_ENCODE_ERR_ARGS;
            }
            uint8_t sc_flag = (sc == prev_sc) ? 0x00u : 0x40u;
            uint64_t need = (uint64_t)(rank >= 0 ? 1u : (tok < 16384u ? 2u : 3u)) + (uint64_t)(sc_flag ? 1u : 0u);
            if ((out_pos - row_start) + need > 255u) {
                return COUNT_ENCODE_ERR_ROW_LEN;
            }
            if (out_pos > out_cap || need > out_cap - out_pos) {
                return COUNT_ENCODE_ERR_CAPACITY;
            }
            if (rank >= 0) {
                out_buf[out_pos++] = (uint8_t)((uint8_t)rank | sc_flag);
            } else if (tok < 16384u) {
                out_buf[out_pos++] = (uint8_t)(0x80u | sc_flag | (uint8_t)(tok >> 8));
                out_buf[out_pos++] = (uint8_t)(tok & 0xFFu);
            } else {
                out_buf[out_pos++] = (uint8_t)(COMPACT_ESCAPE_IDX | sc_flag);
                out_buf[out_pos++] = (uint8_t)(tok & 0xFFu);
                out_buf[out_pos++] = (uint8_t)(tok >> 8);
            }
            if (sc_flag) {
                out_buf[out_pos++] = sc;
                prev_sc = sc;
            }
        }
        row_lens[r] = (uint8_t)(out_pos - row_start);
    }
    *out_written = out_pos;
    return COUNT_ENCODE_OK;
}

static void flush_batch_compact(
    const uint32_t *buckets,
    const uint32_t *keys,
    uint32_t rows_u32,
    const uint8_t *blocks,
    const uint8_t *entries,
    uint64_t entries_len,
    const uint16_t *hot_tokens,
    const float *levels,
    float denom,
    int scale_by_orders,
    int k,
    int count,
    const uint32_t *qbkt,
    const uint32_t *qsuf,
    const int64_t *qpos,
    int64_t *out_tokens,
    float *out_weights
) {
    for (int q = 0; q < count; q++) {
        __builtin_prefetch(&buckets[qbkt[q]], 0, 3);
    }

    uint32_t lo[COUNT_BATCH];
    uint32_t hi[COUNT_BATCH];
    uint32_t rem[COUNT_BATCH];
    uint32_t max_rem = 0;
    for (int q = 0; q < count; q++) {
        uint32_t b = qbkt[q];
        uint32_t l = buckets[b];
        uint32_t r = buckets[b + 1];
        if (l >= r || r > rows_u32) {
            lo[q] = 0;
            hi[q] = 0;
            rem[q] = 0;
        } else {
            lo[q] = l;
            hi[q] = r;
            uint32_t span = r - l;
            rem[q] = span;
            if (span > max_rem) {
                max_rem = span;
            }
        }
    }
    if (max_rem == 0) {
        return;
    }

    while (max_rem > 1) {
        uint32_t next_max = 0;
        for (int q = 0; q < count; q++) {
            if (rem[q] > 1) {
                __builtin_prefetch(&keys[lo[q] + (rem[q] >> 1)], 0, 3);
            }
        }
        for (int q = 0; q < count; q++) {
            uint32_t span = rem[q];
            if (span > 1) {
                uint32_t half = span >> 1;
                uint32_t mid = lo[q] + half;
                if (keys[mid] < qsuf[q]) {
                    lo[q] = mid;
                }
                span -= half;
                rem[q] = span;
                if (span > next_max) {
                    next_max = span;
                }
            }
        }
        max_rem = next_max;
    }

    for (int q = 0; q < count; q++) {
        if (rem[q] > 0) {
            __builtin_prefetch(&keys[lo[q]], 0, 3);
        }
    }

    uint32_t pos[COUNT_BATCH];
    int hit[COUNT_BATCH];
    for (int q = 0; q < count; q++) {
        if (rem[q] == 0) {
            hit[q] = 0;
            continue;
        }
        uint32_t p = lo[q];
        if (keys[p] < qsuf[q]) {
            p++;
        }
        pos[q] = p;
        hit[q] = (p < hi[q] && keys[p] == qsuf[q]);
        if (hit[q]) {
            uint64_t blk_idx = (uint64_t)(p / COMPACT_BLOCK_ROWS);
            __builtin_prefetch(blocks + blk_idx * COMPACT_BLOCK_BYTES, 0, 3);
        }
    }

    uint64_t row_off[COUNT_BATCH];
    uint8_t row_len[COUNT_BATCH];
    for (int q = 0; q < count; q++) {
        if (!hit[q]) {
            continue;
        }
        uint32_t p = pos[q];
        uint64_t blk_idx = (uint64_t)(p / COMPACT_BLOCK_ROWS);
        uint32_t in_blk = p % COMPACT_BLOCK_ROWS;
        const uint8_t *blk = blocks + blk_idx * COMPACT_BLOCK_BYTES;
        uint64_t off;
        memcpy(&off, blk, sizeof(off));
        uint32_t delta = 0;
        for (uint32_t i = 0; i < in_blk; i++) {
            delta += (uint32_t)blk[COMPACT_BLOCK_BASE_BYTES + i];
        }
        if (off > entries_len || (uint64_t)delta > entries_len - off) {
            hit[q] = 0;
            continue;
        }
        off += (uint64_t)delta;
        uint8_t rlen = blk[COMPACT_BLOCK_BASE_BYTES + in_blk];
        if ((uint64_t)rlen > entries_len - off) {
            hit[q] = 0;
            continue;
        }
        row_off[q] = off;
        row_len[q] = rlen;
        if (rlen > 0) {
            __builtin_prefetch(entries + off, 0, 3);
        }
    }

    for (int q = 0; q < count; q++) {
        if (!hit[q] || row_len[q] == 0) {
            continue;
        }
        const uint8_t *ptr = entries + row_off[q];
        const uint8_t *end = ptr + row_len[q];
        int64_t *dst_tok = out_tokens + qpos[q];
        float *dst_wt = out_weights + qpos[q];
        uint8_t prev_sc = 0;
        int j = 0;
        while (ptr < end && j < k) {
            uint8_t b0 = *ptr++;
            int has_sc = (b0 & 0x40u) != 0;
            uint16_t tok;
            if (b0 & 0x80u) {
                size_t need = (size_t)(1 + has_sc);
                if ((size_t)(end - ptr) < need) {
                    break;
                }
                tok = (uint16_t)(((uint16_t)(b0 & 0x3Fu) << 8) | (uint16_t)ptr[0]);
                ptr += 1;
            } else {
                uint8_t idx_hot = b0 & 0x3Fu;
                if (idx_hot == COMPACT_ESCAPE_IDX) {
                    size_t need = (size_t)(2 + has_sc);
                    if ((size_t)(end - ptr) < need) {
                        break;
                    }
                    tok = (uint16_t)((uint16_t)ptr[0] | ((uint16_t)ptr[1] << 8));
                    ptr += 2;
                } else {
                    size_t need = (size_t)has_sc;
                    if ((size_t)(end - ptr) < need) {
                        break;
                    }
                    tok = hot_tokens[idx_hot];
                }
            }
            if (has_sc) {
                prev_sc = *ptr++;
            }
            dst_tok[j] = (int64_t)tok;
            dst_wt[j] = scale_by_orders ? (levels[prev_sc] / denom) : levels[prev_sc];
            j++;
        }
    }
}

static void count_lookup_compact_impl(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const uint32_t *const *buckets,
    const int *bucket_bits,
    const uint32_t *const *keys,
    const int64_t *lengths,
    const uint8_t *const *blocks,
    const uint8_t *const *entries,
    const uint64_t *entries_lens,
    const uint16_t *hot_tokens,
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

    init_output_order0(n_pos, k, num_orders, tokens0, scores0, levels, denom, scale_by_orders,
                       out_tokens, out_weights);

    uint32_t qbkt[COUNT_BATCH];
    uint32_t qsuf[COUNT_BATCH];
    int64_t qpos[COUNT_BATCH];

    for (int o = 0; o < num_orders; o++) {
        int L = o + 1;
        int64_t n = lengths[o];
        int bbits = bucket_bits[o];
        if (n <= 0 || n > (int64_t)UINT32_MAX || L > T ||
            bbits < COMPACT_MIN_BUCKET_BITS || bbits > COMPACT_MAX_BUCKET_BITS) {
            continue;
        }
        uint32_t rows_u32 = (uint32_t)n;
        int shift = 48 - bbits;
        const uint32_t *bkt_tab = buckets[o];
        const uint32_t *key_tab = keys[o];
        const uint8_t *blk_tab = blocks[o];
        const uint8_t *ent_tab = entries[o];
        uint64_t ent_len = entries_lens[o];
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
                uint64_t k48 = (((uint64_t)count_mix(h)) ^ (UINT64_C(1) << 63)) >> 16;
                qbkt[count] = (uint32_t)(k48 >> shift);
                qsuf[count] = (uint32_t)k48;
                qpos[count] = (int64_t)b * stride + (int64_t)L * k;
                count++;
                if (count == COUNT_BATCH) {
                    flush_batch_compact(bkt_tab, key_tab, rows_u32, blk_tab, ent_tab, ent_len, hot_tokens,
                                        levels, denom, scale_by_orders, k, count, qbkt, qsuf, qpos,
                                        out_tokens, out_weights);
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
                    uint64_t k48 = (((uint64_t)count_mix(h)) ^ (UINT64_C(1) << 63)) >> 16;
                    qbkt[count] = (uint32_t)(k48 >> shift);
                    qsuf[count] = (uint32_t)k48;
                    qpos[count] = ((int64_t)b * T + t) * stride + (int64_t)L * k;
                    count++;
                    if (count == COUNT_BATCH) {
                        flush_batch_compact(bkt_tab, key_tab, rows_u32, blk_tab, ent_tab, ent_len, hot_tokens,
                                            levels, denom, scale_by_orders, k, count, qbkt, qsuf, qpos,
                                            out_tokens, out_weights);
                        count = 0;
                    }
                }
            }
        }
        if (count > 0) {
            flush_batch_compact(bkt_tab, key_tab, rows_u32, blk_tab, ent_tab, ent_len, hot_tokens,
                                levels, denom, scale_by_orders, k, count, qbkt, qsuf, qpos,
                                out_tokens, out_weights);
        }
    }
}

void count_lookup_compact(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const uint32_t *const *buckets,
    const int *bucket_bits,
    const uint32_t *const *keys,
    const int64_t *lengths,
    const uint8_t *const *blocks,
    const uint8_t *const *entries,
    const uint64_t *entries_lens,
    const uint16_t *hot_tokens,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_weights
) {
    count_lookup_compact_impl(idx, B, T, bos, k, num_orders, buckets, bucket_bits, keys, lengths, blocks,
                              entries, entries_lens, hot_tokens, tokens0, scores0, levels, 1, 0,
                              out_tokens, out_weights);
}

void count_lookup_compact_raw(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const uint32_t *const *buckets,
    const int *bucket_bits,
    const uint32_t *const *keys,
    const int64_t *lengths,
    const uint8_t *const *blocks,
    const uint8_t *const *entries,
    const uint64_t *entries_lens,
    const uint16_t *hot_tokens,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_probs
) {
    count_lookup_compact_impl(idx, B, T, bos, k, num_orders, buckets, bucket_bits, keys, lengths, blocks,
                              entries, entries_lens, hot_tokens, tokens0, scores0, levels, 0, 0,
                              out_tokens, out_probs);
}

void count_lookup_compact_last(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const uint32_t *const *buckets,
    const int *bucket_bits,
    const uint32_t *const *keys,
    const int64_t *lengths,
    const uint8_t *const *blocks,
    const uint8_t *const *entries,
    const uint64_t *entries_lens,
    const uint16_t *hot_tokens,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_weights
) {
    count_lookup_compact_impl(idx, B, T, bos, k, num_orders, buckets, bucket_bits, keys, lengths, blocks,
                              entries, entries_lens, hot_tokens, tokens0, scores0, levels, 1, 1,
                              out_tokens, out_weights);
}

void count_lookup_compact_raw_last(
    const int64_t *idx,
    int B,
    int T,
    int64_t bos,
    int k,
    int num_orders,
    const uint32_t *const *buckets,
    const int *bucket_bits,
    const uint32_t *const *keys,
    const int64_t *lengths,
    const uint8_t *const *blocks,
    const uint8_t *const *entries,
    const uint64_t *entries_lens,
    const uint16_t *hot_tokens,
    const uint16_t *tokens0,
    const uint8_t *scores0,
    const float *levels,
    int64_t *out_tokens,
    float *out_probs
) {
    count_lookup_compact_impl(idx, B, T, bos, k, num_orders, buckets, bucket_bits, keys, lengths, blocks,
                              entries, entries_lens, hot_tokens, tokens0, scores0, levels, 0, 1,
                              out_tokens, out_probs);
}
