// Counted n-grams that keep counting while the model learns, as PAQ's context models do, in a fixed amount of memory.
// For each order k (contexts of the last k tokens, k = 1..orders), a hashed table of buckets; a bucket keeps a check of
// its context's hash and the counts of up to SLOTS next tokens, replacing the least counted one when a new token comes
// (the space-saving rule). Contexts never reach back past a document's BOS (the BOS itself may start one).
// The prediction interpolates from the unigram up through the orders whose context has been seen:
//   p_k(w) = (c_k(w) + d_k p_{k-1}(w)) / (n_k + d_k),
// with c_k the kept counts, n_k their sum and d_k the number of distinct tokens kept (Witten-Bell smoothing).
#include <math.h>
#include <stdint.h>
#include <string.h>

#define SLOTS 6

typedef struct {
    uint32_t check;          // the context hash's upper bits
    uint32_t seen;           // tokens counted in this context, for the gate's features
    uint16_t token[SLOTS];
    uint16_t count[SLOTS];
} Bucket;                    // 32 bytes

static inline uint64_t mix64(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

static inline uint64_t context_hash(const int64_t *row, int t, int k) {
    uint64_t h = 0x9E3779B97F4A7C15ull * (uint64_t)(k + 1);
    for (int i = t - k + 1; i <= t; i++) h = mix64(h ^ (uint64_t)row[i]);
    return h;
}

static inline Bucket *find(Bucket *tables, int64_t buckets, int k, uint64_t h) {
    return tables + (int64_t)(k - 1) * buckets + (int64_t)(h & (uint64_t)(buckets - 1));
}

static void add(Bucket *b, uint16_t token) {
    int slot = -1, least = 0;
    for (int i = 0; i < SLOTS; i++) {
        if (b->count[i] && b->token[i] == token) { slot = i; break; }
        if (b->count[i] < b->count[least]) least = i;
    }
    if (slot < 0) {                       // a new token takes the least counted slot, keeping its count (space-saving)
        slot = least;
        b->token[slot] = token;
    }
    if (b->count[slot] == UINT16_MAX)     // halve every count before one overflows
        for (int i = 0; i < SLOTS; i++) b->count[i] >>= 1;
    b->count[slot] += 1;
    if (b->seen < UINT32_MAX) b->seen += 1;
}

// Count every target y[t] after the contexts that end at x[t]. Targets below zero are skipped.
void ngram_update(Bucket *tables, int64_t buckets, int orders, uint64_t *unigram, const int64_t *x, const int64_t *y,
                  int B, int T, int64_t bos) {
    for (int b = 0; b < B; b++) {
        const int64_t *row = x + (int64_t)b * T, *next = y + (int64_t)b * T;
        int start = 0;
        for (int t = 0; t < T; t++) {
            if (row[t] == bos) start = t;
            if (next[t] < 0) continue;
            unigram[next[t]] += 1;
            for (int k = 1; k <= orders && t - k + 1 >= start; k++) {
                uint64_t h = context_hash(row, t, k);
                Bucket *bucket = find(tables, buckets, k, h);
                if (bucket->check != (uint32_t)(h >> 32)) {   // another context had it: start over
                    memset(bucket, 0, sizeof *bucket);
                    bucket->check = (uint32_t)(h >> 32);
                }
                add(bucket, (uint16_t)next[t]);
            }
        }
    }
}

// The interpolated probability of every token (out: B*T*vocab floats, log-probabilities) or, when out is NULL, of the
// targets only (logp: B*T); features: B*T*orders, log(1 + tokens counted) of each order's context (0 when unseen).
static void predict(const Bucket *tables, int64_t buckets, int orders, const uint64_t *unigram, int vocab,
                    const int64_t *x, const int64_t *y, int B, int T, int64_t bos, float *logp, float *out,
                    float *features) {
    double total = 0;
    for (int w = 0; w < vocab; w++) total += unigram[w];
    for (int b = 0; b < B; b++) {
        const int64_t *row = x + (int64_t)b * T;
        int start = 0;
        for (int t = 0; t < T; t++) {
            if (row[t] == bos) start = t;
            int64_t at = (int64_t)b * T + t;
            float *dist = out ? out + at * vocab : NULL;
            int64_t target = y ? y[at] : -1;
            double p = target >= 0 ? (unigram[target] + 1.0) / (total + vocab) : 0.0;
            if (dist)
                for (int w = 0; w < vocab; w++) dist[w] = (float)((unigram[w] + 1.0) / (total + vocab));
            for (int k = 1; k <= orders; k++) {
                features[at * orders + k - 1] = 0.0f;
                if (t - k + 1 < start) continue;
                uint64_t h = context_hash(row, t, k);
                const Bucket *bucket = find((Bucket *)tables, buckets, k, h);
                if (bucket->check != (uint32_t)(h >> 32) || bucket->seen == 0) continue;
                double n = 0, d = 0, c = 0;
                for (int i = 0; i < SLOTS; i++)
                    if (bucket->count[i]) {
                        n += bucket->count[i];
                        d += 1;
                        if (bucket->token[i] == target) c = bucket->count[i];
                    }
                features[at * orders + k - 1] = (float)log1p((double)bucket->seen);
                if (target >= 0) p = (c + d * p) / (n + d);
                if (dist) {
                    float scale = (float)(d / (n + d));
                    for (int w = 0; w < vocab; w++) dist[w] *= scale;
                    for (int i = 0; i < SLOTS; i++)
                        if (bucket->count[i]) dist[bucket->token[i]] += (float)(bucket->count[i] / (n + d));
                }
            }
            if (logp) logp[at] = target >= 0 ? (float)log(p) : 0.0f;
            if (dist)
                for (int w = 0; w < vocab; w++) dist[w] = logf(dist[w]);
        }
    }
}

void ngram_targets(const Bucket *tables, int64_t buckets, int orders, const uint64_t *unigram, int vocab,
                   const int64_t *x, const int64_t *y, int B, int T, int64_t bos, float *logp, float *features) {
    predict(tables, buckets, orders, unigram, vocab, x, y, B, T, bos, logp, NULL, features);
}

void ngram_distributions(const Bucket *tables, int64_t buckets, int orders, const uint64_t *unigram, int vocab,
                         const int64_t *x, int B, int T, int64_t bos, float *out, float *features) {
    predict(tables, buckets, orders, unigram, vocab, x, NULL, B, T, bos, NULL, out, features);
}
