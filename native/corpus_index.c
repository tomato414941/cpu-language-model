// A corpus index: a corpus kept whole and indexed, so that the tokens that end at a position can be looked up in it
// and what followed them counted: an n-gram model whose order is as long as the match, as infini-gram's. The corpus
// is kept reversed, with the suffix array of the reversed text (libsais). The suffixes that start with a context read
// backwards, its last token first, are one interval of the array, and a context one token longer has its interval
// inside it. The token that followed the occurrence at the reversed text's position p is the one at p - 1.
// The prediction starts from a base distribution (uniform, or one that is given) and interpolates up through the
// orders k whose context occurs in the corpus, by absolute discounting:
//   p_k(w) = (max(c_k(w) - d_k, 0) + d_k t_k p_{k-1}(w)) / m_k,
// with m_k the occurrences counted, c_k(w) those followed by w, t_k the distinct tokens that followed and d_k the
// order's discount (at most 1). An order with more than `samples` occurrences counts that many of them, evenly spaced.
// Counted exactly instead, a target's prediction needs no samples: the occurrences followed by the target are those of
// the target and then the context read backwards, one interval found as the context's is, and the orders interpolate
// with a prior (a Dirichlet's) where the discounts were:
//   p_k(w) = (c_k(w) + a_k p_{k-1}(w)) / (m_k + a_k),
// with m_k all of the context's occurrences but one at the corpus's end, where nothing followed.
// Contexts never reach back past a document's BOS (the BOS itself may start one).
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "libsais16.h"

// The suffix array of text[0..n): 0, or libsais's error.
int corpus_index_sort(const uint16_t *text, int32_t *suffixes, int32_t n) {
    return libsais16(text, suffixes, n, 0, NULL);
}

// The token `depth` tokens into the suffix of rank i, or -1 past the text's end (a shorter suffix sorts first).
static inline int symbol(const uint16_t *text, const int32_t *suffixes, int64_t n, int64_t i, int depth) {
    int64_t p = (int64_t)suffixes[i] + depth;
    return p < n ? text[p] : -1;
}

// Narrow [*lo, *hi), whose suffixes share their first `depth` tokens, to those whose next token is `token`.
static void narrow(const uint16_t *text, const int32_t *suffixes, int64_t n, int depth, int token, int64_t *lo,
                   int64_t *hi) {
    int64_t l = *lo, h = *hi;
    while (l < h) {
        int64_t mid = l + (h - l) / 2;
        if (symbol(text, suffixes, n, mid, depth) < token) l = mid + 1; else h = mid;
    }
    *lo = l;
    h = *hi;
    while (l < h) {
        int64_t mid = l + (h - l) / 2;
        if (symbol(text, suffixes, n, mid, depth) <= token) l = mid + 1; else h = mid;
    }
    *hi = l;
}

// The targets' shares under each of `settings` ways of using the counts (counted, passed: B*T*settings), or every
// token's log-probability under the first setting (out: B*T*vocab). A setting uses the orders from lowest[s] up, with
// the discounts discounts[s*(orders+1) + k] for order k. A target's probability is counted + passed * p0, with p0 its
// probability under whatever the prediction starts from: counted is what the corpus's counts give the target
// themselves and passed what they leave to the start, both as logarithms, so that the counts are looked up without
// knowing the start. The distributions start from `base` (log-probabilities, B*T*vocab) or from the uniform
// distribution. first[w] is the rank of the first suffix that starts with token w (vocab + 1 entries). features:
// B*T*2, log(1 + the longest order whose context occurs) and log(1 + its occurrences).
static void predict(const uint16_t *text, const int32_t *suffixes, int64_t n, const int64_t *first, int vocab,
                    const int64_t *x, const int64_t *y, int B, int T, int64_t bos, int orders, int samples,
                    int settings, const int32_t *lowest, const float *discounts, const float *base, double *counted,
                    double *passed, float *out, float *features, int exact, int64_t last) {
    uint16_t *count = calloc((size_t)vocab, sizeof *count), *seen = malloc((size_t)vocab * sizeof *seen);
    double *own = malloc((size_t)settings * sizeof *own), *rest = malloc((size_t)settings * sizeof *rest);
    int least = orders + 1;
    for (int s = 0; s < settings; s++)
        if (lowest[s] < least) least = lowest[s];
    for (int b = 0; b < B; b++) {
        const int64_t *row = x + (int64_t)b * T;
        int start = 0;
        for (int t = 0; t < T; t++) {
            if (row[t] == bos) start = t;
            int64_t at = (int64_t)b * T + t;
            int64_t target = y ? y[at] : -1;
            float *dist = out ? out + at * vocab : NULL;
            if (target >= vocab) target = -1;
            for (int s = 0; s < settings; s++) own[s] = 0.0, rest[s] = 1.0;
            if (dist)
                for (int w = 0; w < vocab; w++) dist[w] = base ? expf(base[at * vocab + w]) : 1.0f / vocab;
            int64_t lo = 0, hi = n, occurrences = 0, target_lo = 0, target_hi = 0;
            int longest = 0;
            for (int k = 1; k <= orders && t - k + 1 >= start; k++) {
                int64_t token = row[t - k + 1];
                if (token < 0 || token >= vocab) break;
                if (k == 1) {
                    lo = first[token];
                    hi = first[token + 1];
                } else {
                    narrow(text, suffixes, n, k - 1, (int)token, &lo, &hi);
                }
                if (lo >= hi) break;
                longest = k;
                occurrences = hi - lo;
                if (exact && target >= 0) {  // the target, then the context read backwards: those it followed
                    if (k == 1) target_lo = first[target], target_hi = first[target + 1];
                    if (target_lo < target_hi) narrow(text, suffixes, n, k, (int)token, &target_lo, &target_hi);
                }
                if (k < least) continue;
                if (exact) {
                    if (target < 0) continue;
                    double m = (double)(occurrences - (lo <= last && last < hi)), c = (double)(target_hi - target_lo);
                    for (int s = 0; s < settings; s++) {
                        if (k < lowest[s]) continue;
                        double a = discounts[s * (orders + 1) + k];
                        own[s] = (c + a * own[s]) / (m + a);
                        rest[s] *= a / (m + a);
                    }
                    continue;
                }
                int64_t take = occurrences <= samples ? occurrences : samples;
                int types = 0, total = 0;
                for (int64_t j = 0; j < take; j++) {
                    int64_t i = take == occurrences ? lo + j : lo + (2 * j + 1) * occurrences / (2 * take);
                    int64_t position = suffixes[i];
                    if (position == 0) continue;            // the corpus ends here: nothing followed
                    uint16_t w = text[position - 1];
                    if (!count[w]++) seen[types++] = w;
                    total++;
                }
                if (total) {
                    if (target >= 0)
                        for (int s = 0; s < settings; s++) {
                            if (k < lowest[s]) continue;
                            double d = discounts[s * (orders + 1) + k], c = count[target], back = d * types / total;
                            own[s] = (c > 0 ? c - d : 0.0) / total + back * own[s];
                            rest[s] *= back;
                        }
                    if (dist) {
                        float d = discounts[k], back = d * types / total;
                        for (int w = 0; w < vocab; w++) dist[w] *= back;
                        for (int j = 0; j < types; j++) dist[seen[j]] += (count[seen[j]] - d) / total;
                    }
                }
                for (int j = 0; j < types; j++) count[seen[j]] = 0;
            }
            features[at * 2] = (float)log1p((double)longest);
            features[at * 2 + 1] = (float)log1p((double)occurrences);
            if (counted)   // without a target: all of the probability, and nothing left to the start
                for (int s = 0; s < settings; s++) {
                    counted[at * settings + s] = target >= 0 ? log(own[s]) : 0.0;
                    passed[at * settings + s] = target >= 0 ? log(rest[s]) : -INFINITY;
                }
            if (dist)
                for (int w = 0; w < vocab; w++) dist[w] = logf(dist[w]);
        }
    }
    free(count);
    free(seen);
    free(own);
    free(rest);
}

void corpus_index_shares(const uint16_t *text, const int32_t *suffixes, int64_t n, const int64_t *first, int vocab,
                         const int64_t *x, const int64_t *y, int B, int T, int64_t bos, int orders, int samples,
                         int settings, const int32_t *lowest, const float *discounts, double *counted,
                         double *passed, float *features) {
    predict(text, suffixes, n, first, vocab, x, y, B, T, bos, orders, samples, settings, lowest, discounts, NULL,
            counted, passed, NULL, features, 0, -1);
}

// What the corpus suggests at each position of x (B*T), for a model to read beside the tokens: the longest order
// whose context occurs (length, 0 if none), the token that most often followed that context among at most `samples`
// of its occurrences evenly spaced (predicted, -1 if none) and its share of them (share). The context never reaches
// back past a document's BOS.
void corpus_index_suggest(const uint16_t *text, const int32_t *suffixes, int64_t n, const int64_t *first, int vocab,
                          const int64_t *x, int B, int T, int64_t bos, int orders, int samples, int64_t *predicted,
                          int32_t *length, float *share) {
    uint16_t *count = calloc((size_t)vocab, sizeof *count), *seen = malloc((size_t)vocab * sizeof *seen);
    for (int b = 0; b < B; b++) {
        const int64_t *row = x + (int64_t)b * T;
        int start = 0;
        for (int t = 0; t < T; t++) {
            if (row[t] == bos) start = t;
            int64_t at = (int64_t)b * T + t, lo = 0, hi = n, best_lo = 0, best_hi = 0;
            int longest = 0;
            for (int k = 1; k <= orders && t - k + 1 >= start; k++) {
                int64_t token = row[t - k + 1];
                if (token < 0 || token >= vocab) break;
                if (k == 1) {
                    lo = first[token];
                    hi = first[token + 1];
                } else {
                    narrow(text, suffixes, n, k - 1, (int)token, &lo, &hi);
                }
                if (lo >= hi) break;
                longest = k, best_lo = lo, best_hi = hi;
            }
            predicted[at] = -1, length[at] = longest, share[at] = 0.0f;
            if (!longest) continue;
            int64_t occurrences = best_hi - best_lo, take = occurrences <= samples ? occurrences : samples;
            int types = 0, total = 0;
            for (int64_t j = 0; j < take; j++) {
                int64_t i = take == occurrences ? best_lo + j : best_lo + (2 * j + 1) * occurrences / (2 * take);
                int64_t position = suffixes[i];
                if (position == 0) continue;  // the corpus ends here: nothing followed
                uint16_t w = text[position - 1];
                if (!count[w]++) seen[types++] = w;
                total++;
            }
            int best = -1, most = 0;
            for (int j = 0; j < types; j++) {
                if (count[seen[j]] > most) most = count[seen[j]], best = seen[j];
                count[seen[j]] = 0;
            }
            if (total) predicted[at] = best, share[at] = (float)most / (float)total;
        }
    }
    free(count);
    free(seen);
}

// The targets' shares counted exactly, each setting with its priors (priors[s*(orders+1) + k], above zero) where
// corpus_index_shares has discounts. last: the rank of the suffix that starts at the reversed text's position 0, the
// corpus's last token, which nothing followed.
void corpus_index_exact_shares(const uint16_t *text, const int32_t *suffixes, int64_t n, int64_t last,
                               const int64_t *first, int vocab, const int64_t *x, const int64_t *y, int B, int T,
                               int64_t bos, int orders, int settings, const int32_t *lowest, const float *priors,
                               double *counted, double *passed, float *features) {
    predict(text, suffixes, n, first, vocab, x, y, B, T, bos, orders, 1, settings, lowest, priors, NULL, counted,
            passed, NULL, features, 1, last);
}

void corpus_index_distributions(const uint16_t *text, const int32_t *suffixes, int64_t n, const int64_t *first,
                                int vocab, const int64_t *x, int B, int T, int64_t bos, int orders, int samples,
                                int lowest, const float *discounts, const float *base, float *out, float *features) {
    int32_t low = lowest;
    predict(text, suffixes, n, first, vocab, x, NULL, B, T, bos, orders, samples, 1, &low, discounts, base, NULL,
            NULL, out, features, 0, -1);
}
