// The match model's search, as in PAQ: at each position, the longest earlier repeat (within the same document of the
// same row) of the tokens that end there, and the token that followed it. A match grows by one token when the next
// token continues it; otherwise the last MINLEN tokens are looked up in a hash table of their latest positions.
#include <stdint.h>
#include <string.h>

#define BITS 12
#define SLOTS (1 << BITS)

static inline uint32_t key(const int64_t *row, int t, int minlen) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int k = t - minlen + 1; k <= t; k++) {
        h = (h ^ (uint64_t)row[k]) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 29;
    }
    return (uint32_t)(h >> (64 - BITS));
}

// x: B rows of T tokens. For every position t, pred[t] is the token that followed the earlier occurrence of the
// longest match ending at t (-1 if none) and len[t] the match's length in tokens (0 if none). bos starts a document:
// matches never reach back across it.
void match_predict(const int64_t *x, int B, int T, int64_t bos, int minlen, int64_t *pred, int32_t *len) {
    int32_t table[SLOTS];
    for (int b = 0; b < B; b++) {
        const int64_t *row = x + (int64_t)b * T;
        int64_t *p = pred + (int64_t)b * T;
        int32_t *l = len + (int64_t)b * T;
        memset(table, -1, sizeof table);
        int start = 0;         // first position of the current document
        int ptr = -1, run = 0; // the earlier position whose successor is predicted, and the match length
        for (int t = 0; t < T; t++) {
            if (row[t] == bos) {
                memset(table, -1, sizeof table);
                start = t + 1;
                ptr = -1;
                run = 0;
                p[t] = -1;
                l[t] = 0;
                continue;
            }
            if (ptr >= 0 && row[ptr + 1] == row[t]) {  // ptr <= t - 2 here, so its successor is known
                ptr += 1;
                run += 1;
            } else {
                ptr = -1;
                run = 0;
            }
            if (t - start + 1 >= minlen) {
                uint32_t k = key(row, t, minlen);
                if (ptr < 0 && table[k] >= start) {
                    int s = table[k], n = 0;  // verify and measure the candidate, which the hash may have confused
                    while (n < t - start + 1 && s - n >= start && row[s - n] == row[t - n]) n++;
                    if (n >= minlen) {
                        ptr = s;
                        run = n;
                    }
                }
                table[k] = t;
            }
            if (ptr >= 0) {  // ptr < t, so its successor is at most the current token
                p[t] = row[ptr + 1];
                l[t] = run;
            } else {
                p[t] = -1;
                l[t] = 0;
            }
        }
    }
}
