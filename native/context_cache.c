// Causal in-context higher-order suffix working memory.
// For each row independently, maintains exact continuation counts for every suffix of length 1..max_order within the
// current document (resetting cleanly at each BOS token). Every node stores its 64-bit hash, order, and an exemplar
// end position in the row so bucket lookups verify exact token equality with zero hash-collision corruption.
// Thread-safe: all scratch memory is allocated per call and freed before return.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HASH_SEED UINT64_C(0x9E3779B97F4A7C15)
#define MAX_TABLE_CAP ((size_t)1 << 20)
#define MIN_TABLE_CAP ((size_t)256)
#define CTX_MAX_ORDER 64

#define CTX_OK 0
#define CTX_ERR_INVALID 1
#define CTX_ERR_OVERFLOW 2
#define CTX_ERR_NOMEM 3
#define CTX_ERR_TOKEN_OOB 4

typedef struct {
    uint64_t hash;
    int32_t sample_end;
    int32_t next_bucket;
    int32_t edge_head;
    int32_t total;
    int32_t top;
    int32_t types;
    int32_t order;
} SuffixNode;

typedef struct {
    int64_t token;
    int32_t count;
    int32_t next;
} SuffixEdge;

typedef struct {
    SuffixNode *nodes;
    SuffixEdge *edges;
    int32_t *buckets;
    int32_t *dirty;
    size_t cap;
    uint64_t mask;
    size_t num_nodes;
    size_t num_edges;
    size_t num_dirty;
} SuffixTable;

static inline uint64_t mix64(uint64_t h) {
    h ^= h >> 33;
    h *= UINT64_C(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h *= UINT64_C(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    return h;
}

static size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n && p < ((size_t)1 << 30)) {
        p <<= 1;
    }
    return p;
}

static int table_init(SuffixTable *tbl, size_t max_nodes) {
    memset(tbl, 0, sizeof(*tbl));
    if (max_nodes == 0 || max_nodes > (size_t)INT32_MAX) {
        return CTX_ERR_OVERFLOW;
    }
    if (max_nodes > SIZE_MAX / sizeof(SuffixNode) || max_nodes > SIZE_MAX / sizeof(SuffixEdge)) {
        return CTX_ERR_OVERFLOW;
    }
    size_t target = (max_nodes > MAX_TABLE_CAP / 2) ? MAX_TABLE_CAP : (max_nodes * 2);
    if (target < MIN_TABLE_CAP) {
        target = MIN_TABLE_CAP;
    }
    size_t cap = next_pow2(target);

    tbl->nodes = (SuffixNode *)malloc(max_nodes * sizeof(SuffixNode));
    tbl->edges = (SuffixEdge *)malloc(max_nodes * sizeof(SuffixEdge));
    tbl->buckets = (int32_t *)malloc(cap * sizeof(int32_t));
    tbl->dirty = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!tbl->nodes || !tbl->edges || !tbl->buckets || !tbl->dirty) {
        free(tbl->nodes);
        free(tbl->edges);
        free(tbl->buckets);
        free(tbl->dirty);
        memset(tbl, 0, sizeof(*tbl));
        return CTX_ERR_NOMEM;
    }
    for (size_t i = 0; i < cap; i++) {
        tbl->buckets[i] = -1;
    }
    tbl->cap = cap;
    tbl->mask = (uint64_t)(cap - 1);
    return CTX_OK;
}

static void table_free(SuffixTable *tbl) {
    free(tbl->nodes);
    free(tbl->edges);
    free(tbl->buckets);
    free(tbl->dirty);
    memset(tbl, 0, sizeof(*tbl));
}

// Reset in O(used_buckets) so rows with many BOS tokens remain O(T).
static inline void table_clear(SuffixTable *tbl) {
    for (size_t i = 0; i < tbl->num_dirty; i++) {
        tbl->buckets[tbl->dirty[i]] = -1;
    }
    tbl->num_dirty = 0;
    tbl->num_nodes = 0;
    tbl->num_edges = 0;
}

static inline int context_equal(const int64_t *row, int32_t end_a, int32_t end_b, int32_t order) {
    for (int32_t j = 0; j < order; j++) {
        if (row[end_a - j] != row[end_b - j]) {
            return 0;
        }
    }
    return 1;
}

static void table_insert(SuffixTable *tbl, const int64_t *row, int32_t end_pos, int32_t max_k, int64_t next_tok) {
    uint64_t h = HASH_SEED;
    for (int32_t k = 1; k <= max_k; k++) {
        h = mix64(h ^ ((uint64_t)row[end_pos - (k - 1)] + HASH_SEED));
        size_t bidx = (size_t)(h & tbl->mask);
        int32_t nidx = tbl->buckets[bidx];
        while (nidx != -1) {
            SuffixNode *node = &tbl->nodes[nidx];
            if (node->order == k && node->hash == h && context_equal(row, node->sample_end, end_pos, k)) {
                break;
            }
            nidx = node->next_bucket;
        }
        SuffixNode *node;
        if (nidx == -1) {
            nidx = (int32_t)(tbl->num_nodes++);
            node = &tbl->nodes[nidx];
            node->hash = h;
            node->sample_end = end_pos;
            node->order = k;
            node->edge_head = -1;
            node->total = 0;
            node->top = 0;
            node->types = 0;
            if (tbl->buckets[bidx] == -1) {
                tbl->dirty[tbl->num_dirty++] = (int32_t)bidx;
            }
            node->next_bucket = tbl->buckets[bidx];
            tbl->buckets[bidx] = nidx;
        } else {
            node = &tbl->nodes[nidx];
        }

        int32_t e = node->edge_head;
        while (e != -1) {
            if (tbl->edges[e].token == next_tok) {
                tbl->edges[e].count += 1;
                node->total += 1;
                if (tbl->edges[e].count > node->top) {
                    node->top = tbl->edges[e].count;
                }
                break;
            }
            e = tbl->edges[e].next;
        }
        if (e == -1) {
            int32_t ne = (int32_t)(tbl->num_edges++);
            tbl->edges[ne].token = next_tok;
            tbl->edges[ne].count = 1;
            tbl->edges[ne].next = node->edge_head;
            node->edge_head = ne;
            node->total += 1;
            node->types += 1;
            if (node->top < 1) {
                node->top = 1;
            }
        }
    }
}

// Scan upward from k = 1..max_k; a longer suffix can exist only if its (k - 1)-suffix also exists.
static const SuffixNode *table_query(const SuffixTable *tbl, const int64_t *row, int32_t end_pos, int32_t max_k) {
    const SuffixNode *best = NULL;
    uint64_t h = HASH_SEED;
    for (int32_t k = 1; k <= max_k; k++) {
        h = mix64(h ^ ((uint64_t)row[end_pos - (k - 1)] + HASH_SEED));
        size_t bidx = (size_t)(h & tbl->mask);
        int32_t nidx = tbl->buckets[bidx];
        const SuffixNode *found = NULL;
        while (nidx != -1) {
            const SuffixNode *node = &tbl->nodes[nidx];
            if (node->order == k && node->hash == h && context_equal(row, node->sample_end, end_pos, k)) {
                found = node;
                break;
            }
            nidx = node->next_bucket;
        }
        if (found == NULL) {
            break;
        }
        best = found;
    }
    return best;
}

static inline int cand_beats(int32_t cnt_a, int64_t tok_a, int32_t cnt_b, int64_t tok_b) {
    return (cnt_a > cnt_b) || (cnt_a == cnt_b && tok_a < tok_b);
}

static void extract_top_k(
    const SuffixTable *tbl,
    const SuffixNode *node,
    int top_k,
    int32_t *top_cnt_buf,
    int64_t *dst_tok,
    float *dst_prob
) {
    int filled = 0;
    for (int32_t e = node->edge_head; e != -1; e = tbl->edges[e].next) {
        int64_t tok = tbl->edges[e].token;
        int32_t cnt = tbl->edges[e].count;
        if (filled == top_k && !cand_beats(cnt, tok, top_cnt_buf[top_k - 1], dst_tok[top_k - 1])) {
            continue;
        }
        int pos = (filled < top_k) ? filled : (top_k - 1);
        if (filled < top_k) {
            filled++;
        }
        while (pos > 0 && cand_beats(cnt, tok, top_cnt_buf[pos - 1], dst_tok[pos - 1])) {
            top_cnt_buf[pos] = top_cnt_buf[pos - 1];
            dst_tok[pos] = dst_tok[pos - 1];
            pos--;
        }
        top_cnt_buf[pos] = cnt;
        dst_tok[pos] = tok;
    }
    double denom = (double)node->total;
    for (int i = 0; i < filled; i++) {
        dst_prob[i] = (float)((double)top_cnt_buf[i] / denom);
    }
    for (int i = filled; i < top_k; i++) {
        dst_tok[i] = 0;
        dst_prob[i] = 0.0f;
    }
}

static void zero_scan_outputs(
    size_t n_pos,
    int top_k,
    int32_t *out_order,
    int32_t *out_total,
    int32_t *out_top,
    int32_t *out_types,
    float *out_target_prob,
    int64_t *out_cand_toks,
    float *out_cand_probs
) {
    if (out_order) {
        memset(out_order, 0, n_pos * sizeof(int32_t));
    }
    if (out_total) {
        memset(out_total, 0, n_pos * sizeof(int32_t));
    }
    if (out_top) {
        memset(out_top, 0, n_pos * sizeof(int32_t));
    }
    if (out_types) {
        memset(out_types, 0, n_pos * sizeof(int32_t));
    }
    if (out_target_prob) {
        memset(out_target_prob, 0, n_pos * sizeof(float));
    }
    if (out_cand_toks && out_cand_probs && top_k > 0) {
        size_t n_cand = n_pos * (size_t)top_k;
        memset(out_cand_toks, 0, n_cand * sizeof(int64_t));
        memset(out_cand_probs, 0, n_cand * sizeof(float));
    }
}

int context_cache_scan_targets_v2(
    const int64_t *idx,
    const int64_t *y,
    const uint8_t *learn_mask,
    int B,
    int T,
    int64_t bos,
    int max_order,
    int top_k,
    int32_t *out_order,
    int32_t *out_total,
    int32_t *out_top,
    int32_t *out_types,
    float *out_target_prob,
    int64_t *out_cand_toks,
    float *out_cand_probs
) {
    if (B < 0 || T < 0 || top_k < 0 || max_order < 1 || max_order > CTX_MAX_ORDER) {
        return CTX_ERR_INVALID;
    }
    if (B == 0 || T == 0) {
        return CTX_OK;
    }
    if (idx == NULL) {
        return CTX_ERR_INVALID;
    }
    if ((size_t)B > SIZE_MAX / (size_t)T) {
        return CTX_ERR_OVERFLOW;
    }
    size_t n_pos = (size_t)B * (size_t)T;
    int want_cands = (out_cand_toks != NULL && out_cand_probs != NULL && top_k > 0);
    if (want_cands && n_pos > SIZE_MAX / (size_t)top_k) {
        return CTX_ERR_OVERFLOW;
    }
    if (T <= 1) {
        zero_scan_outputs(n_pos, top_k, out_order, out_total, out_top, out_types,
                          out_target_prob, out_cand_toks, out_cand_probs);
        return CTX_OK;
    }

    int eff_order = (max_order < T - 1) ? max_order : (T - 1);
    if ((size_t)(T - 1) > (size_t)INT32_MAX / (size_t)eff_order) {
        return CTX_ERR_OVERFLOW;
    }
    size_t max_nodes = (size_t)(T - 1) * (size_t)eff_order;
    SuffixTable tbl;
    int rc = table_init(&tbl, max_nodes);
    if (rc != CTX_OK) {
        return rc;
    }

    int32_t *top_cnt_buf = NULL;
    if (want_cands) {
        if ((size_t)top_k > SIZE_MAX / sizeof(int32_t)) {
            table_free(&tbl);
            return CTX_ERR_OVERFLOW;
        }
        top_cnt_buf = (int32_t *)malloc((size_t)top_k * sizeof(int32_t));
        if (!top_cnt_buf) {
            table_free(&tbl);
            return CTX_ERR_NOMEM;
        }
    }

    for (int b = 0; b < B; b++) {
        const int64_t *row = idx + (size_t)b * (size_t)T;
        table_clear(&tbl);
        int start = 0;
        for (int t = 0; t < T; t++) {
            size_t at = (size_t)b * (size_t)T + (size_t)t;
            const SuffixNode *best = NULL;
            if (row[t] == bos) {
                table_clear(&tbl);
                start = t;
            } else {
                int ins_k = t - start;
                if (ins_k > eff_order) {
                    ins_k = eff_order;
                }
                if (ins_k > 0 && (learn_mask == NULL || learn_mask[at] != 0)) {
                    table_insert(&tbl, row, (int32_t)(t - 1), (int32_t)ins_k, row[t]);
                }
                int qry_k = t - start + 1;
                if (qry_k > eff_order) {
                    qry_k = eff_order;
                }
                if (qry_k > 0) {
                    best = table_query(&tbl, row, (int32_t)t, (int32_t)qry_k);
                }
            }

            if (best == NULL) {
                if (out_order) out_order[at] = 0;
                if (out_total) out_total[at] = 0;
                if (out_top) out_top[at] = 0;
                if (out_types) out_types[at] = 0;
                if (out_target_prob) out_target_prob[at] = 0.0f;
                if (want_cands) {
                    int64_t *dt = out_cand_toks + at * (size_t)top_k;
                    float *dp = out_cand_probs + at * (size_t)top_k;
                    for (int i = 0; i < top_k; i++) {
                        dt[i] = 0;
                        dp[i] = 0.0f;
                    }
                }
            } else {
                if (out_order) out_order[at] = best->order;
                if (out_total) out_total[at] = best->total;
                if (out_top) out_top[at] = best->top;
                if (out_types) out_types[at] = best->types;
                if (out_target_prob) {
                    float prob = 0.0f;
                    if (y != NULL && y[at] >= 0) {
                        int64_t target = y[at];
                        for (int32_t e = best->edge_head; e != -1; e = tbl.edges[e].next) {
                            if (tbl.edges[e].token == target) {
                                prob = (float)((double)tbl.edges[e].count / (double)best->total);
                                break;
                            }
                        }
                    }
                    out_target_prob[at] = prob;
                }
                if (want_cands) {
                    extract_top_k(
                        &tbl, best, top_k, top_cnt_buf,
                        out_cand_toks + at * (size_t)top_k,
                        out_cand_probs + at * (size_t)top_k
                    );
                }
            }
        }
    }

    free(top_cnt_buf);
    table_free(&tbl);
    return CTX_OK;
}

int context_cache_mix_logprobs_v2(
    const int64_t *idx,
    const uint8_t *learn_mask,
    const float *lam,
    const float *base_logp,
    int B,
    int T,
    int vocab,
    int64_t bos,
    int max_order,
    float *out_logp
) {
    if (B < 0 || T < 0 || vocab < 0 || max_order < 1 || max_order > CTX_MAX_ORDER) {
        return CTX_ERR_INVALID;
    }
    if (B == 0 || T == 0) {
        return CTX_OK;
    }
    if (vocab <= 0 || idx == NULL || lam == NULL || base_logp == NULL || out_logp == NULL) {
        return CTX_ERR_INVALID;
    }
    if ((size_t)B > SIZE_MAX / (size_t)T) {
        return CTX_ERR_OVERFLOW;
    }
    size_t n_pos = (size_t)B * (size_t)T;
    size_t v_size = (size_t)vocab;
    if (n_pos > SIZE_MAX / v_size || (n_pos * v_size) > SIZE_MAX / sizeof(float)) {
        return CTX_ERR_OVERFLOW;
    }
    for (size_t i = 0; i < n_pos; i++) {
        if (idx[i] < 0 || idx[i] >= (int64_t)vocab) {
            return CTX_ERR_TOKEN_OOB;
        }
    }
    if (T <= 1) {
        if (out_logp != base_logp) {
            memcpy(out_logp, base_logp, n_pos * v_size * sizeof(float));
        }
        return CTX_OK;
    }

    int eff_order = (max_order < T - 1) ? max_order : (T - 1);
    if ((size_t)(T - 1) > (size_t)INT32_MAX / (size_t)eff_order) {
        return CTX_ERR_OVERFLOW;
    }
    size_t max_nodes = (size_t)(T - 1) * (size_t)eff_order;
    SuffixTable tbl;
    int rc = table_init(&tbl, max_nodes);
    if (rc != CTX_OK) {
        return rc;
    }

    for (int b = 0; b < B; b++) {
        const int64_t *row = idx + (size_t)b * (size_t)T;
        table_clear(&tbl);
        int start = 0;
        for (int t = 0; t < T; t++) {
            size_t at = (size_t)b * (size_t)T + (size_t)t;
            const SuffixNode *best = NULL;
            if (row[t] == bos) {
                table_clear(&tbl);
                start = t;
            } else {
                int ins_k = t - start;
                if (ins_k > eff_order) {
                    ins_k = eff_order;
                }
                if (ins_k > 0 && (learn_mask == NULL || learn_mask[at] != 0)) {
                    table_insert(&tbl, row, (int32_t)(t - 1), (int32_t)ins_k, row[t]);
                }
                int qry_k = t - start + 1;
                if (qry_k > eff_order) {
                    qry_k = eff_order;
                }
                if (qry_k > 0) {
                    best = table_query(&tbl, row, (int32_t)t, (int32_t)qry_k);
                }
            }

            const float *src = base_logp + at * v_size;
            float *dst = out_logp + at * v_size;
            double w = (double)lam[at];
            if (best == NULL || !(w > 0.0)) {
                if (dst != src) {
                    memcpy(dst, src, v_size * sizeof(float));
                }
                continue;
            }
            if (w > 1.0 - 1e-7) {
                w = 1.0 - 1e-7;
            }
            double log_keep = log1p(-w);
            double log_w = log(w);
            double inv_total = 1.0 / (double)best->total;
            for (int v = 0; v < vocab; v++) {
                dst[v] = (float)((double)src[v] + log_keep);
            }
            for (int32_t e = best->edge_head; e != -1; e = tbl.edges[e].next) {
                int64_t tok = tbl.edges[e].token;
                double a = (dst == src) ? (double)dst[tok] : ((double)src[tok] + log_keep);
                double b_term = log_w + log((double)tbl.edges[e].count * inv_total);
                double m = (a > b_term) ? a : b_term;
                dst[tok] = (float)(m + log1p(exp(-fabs(a - b_term))));
            }
        }
    }

    table_free(&tbl);
    return CTX_OK;
}

int context_cache_online_lambda_v1(
    const int64_t *idx,
    const int64_t *following,
    const float *base_following_lp,
    const float *lam_prior,
    const float *following_prob,
    int B,
    int T,
    int64_t bos,
    double max_weight,
    double rate,
    double init_bias,
    double logit_bound,
    float *out_lam
) {
    if (B < 0 || T < 0) {
        return CTX_ERR_INVALID;
    }
    if (!isfinite(max_weight) || max_weight < 0.0 || max_weight >= 1.0) {
        return CTX_ERR_INVALID;
    }
    if (!isfinite(rate) || rate < 0.0) {
        return CTX_ERR_INVALID;
    }
    if (!isfinite(init_bias) || !isfinite(logit_bound) || logit_bound <= 0.0) {
        return CTX_ERR_INVALID;
    }
    if (B == 0 || T == 0) {
        return CTX_OK;
    }
    if (idx == NULL || lam_prior == NULL || out_lam == NULL) {
        return CTX_ERR_INVALID;
    }
    if (rate > 0.0 && (following == NULL || base_following_lp == NULL || following_prob == NULL)) {
        return CTX_ERR_INVALID;
    }
    if ((size_t)B > SIZE_MAX / (size_t)T) {
        return CTX_ERR_OVERFLOW;
    }

    double cap = (max_weight < 1.0 - 1e-7) ? max_weight : (1.0 - 1e-7);
    for (int b = 0; b < B; b++) {
        size_t base_off = (size_t)b * (size_t)T;
        double bias = init_bias;
        for (int t = 0; t < T; t++) {
            size_t at = base_off + (size_t)t;
            if (idx[at] == bos) {
                bias = init_bias;
            }
            double w0 = (double)lam_prior[at];
            if (!(w0 > 0.0) || !(cap > 0.0)) {
                out_lam[at] = 0.0f;
                continue;
            }
            double w;
            if (bias == 0.0) {
                w = w0;
            } else {
                double l0 = (w0 < 1e-12) ? 1e-12 : ((w0 > 1.0 - 1e-12) ? (1.0 - 1e-12) : w0);
                double z = log(l0 / (1.0 - l0)) + bias;
                if (z > 30.0) {
                    z = 30.0;
                } else if (z < -30.0) {
                    z = -30.0;
                }
                w = 1.0 / (1.0 + exp(-z));
            }
            if (w > cap) {
                w = cap;
            }
            out_lam[at] = (float)w;

            if (rate > 0.0 && following[at] >= 0 && w > 0.0) {
                double p_cache = (double)following_prob[at];
                double base_lp = (double)base_following_lp[at];
                double share;
                if (!(p_cache > 0.0)) {
                    share = 0.0;
                } else {
                    double log_cache = log(w) + log(p_cache);
                    if (!isfinite(base_lp)) {
                        share = (base_lp < 0.0) ? 1.0 : 0.0;
                    } else {
                        double log_base = log1p(-w) + base_lp;
                        double diff = log_base - log_cache;
                        if (diff > 50.0) {
                            share = 0.0;
                        } else if (diff < -50.0) {
                            share = 1.0;
                        } else {
                            share = 1.0 / (1.0 + exp(diff));
                        }
                    }
                }
                bias += rate * (share - w);
                if (bias > logit_bound) {
                    bias = logit_bound;
                } else if (bias < -logit_bound) {
                    bias = -logit_bound;
                }
            }
        }
    }
    return CTX_OK;
}
