// Byte-level syntax state after each token. A row and a BOS both start from the same empty state.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum Mode {
    CODE, SLASH, LINE_COMMENT, BLOCK_COMMENT, SINGLE, DOUBLE, BACKTICK, TRIPLE_SINGLE, TRIPLE_DOUBLE,
};

enum Progress {
    NO_PROGRESS, ONE_QUOTE, TWO_QUOTES, ESCAPED,
};

typedef struct {
    uint32_t depth[3];
    uint8_t indent;
    uint8_t in_body;
    uint8_t mode;
    uint8_t progress;
    uint8_t after_cr;
} SyntaxState;

size_t syntax_state_size(void) {
    return sizeof(SyntaxState);
}

static inline void line(SyntaxState *s, uint8_t c) {
    if (c == '\n' || c == '\r') {
        s->indent = s->in_body = 0;
    } else if (!s->in_body) {
        if (c == ' ' || c == '\t') {
            unsigned next = c == ' ' ? s->indent + 1u : (s->indent + 8u) & ~7u;
            s->indent = next < UINT8_MAX ? next : UINT8_MAX;
        } else {
            s->in_body = 1;
        }
    }
}

static inline void code(SyntaxState *s, uint8_t c) {
    switch (c) {
    case '(': if (s->depth[0] < UINT32_MAX) ++s->depth[0]; break;
    case ')': if (s->depth[0]) --s->depth[0]; break;
    case '[': if (s->depth[1] < UINT32_MAX) ++s->depth[1]; break;
    case ']': if (s->depth[1]) --s->depth[1]; break;
    case '{': if (s->depth[2] < UINT32_MAX) ++s->depth[2]; break;
    case '}': if (s->depth[2]) --s->depth[2]; break;
    case '#': s->mode = LINE_COMMENT; break;
    case '/': s->mode = SLASH; break;
    case '\'': s->mode = SINGLE; s->progress = ONE_QUOTE; break;
    case '"': s->mode = DOUBLE; s->progress = ONE_QUOTE; break;
    case '`': s->mode = BACKTICK; break;
    }
}

static inline void quoted(SyntaxState *s, uint8_t c, uint8_t quote, int triple) {
    if (s->progress == ESCAPED) {
        s->progress = NO_PROGRESS;
    } else if (triple && c == quote) {
        if (s->progress == TWO_QUOTES) {
            s->mode = CODE;
            s->progress = NO_PROGRESS;
        } else {
            ++s->progress;
        }
    } else if (!triple && s->progress == TWO_QUOTES) {
        // Two quotes form an empty string unless the byte after them starts a triple-quoted string.
        s->progress = NO_PROGRESS;
        if (c == quote) {
            s->mode = quote == '\'' ? TRIPLE_SINGLE : TRIPLE_DOUBLE;
        } else {
            s->mode = CODE;
            code(s, c);
        }
    } else if (!triple && c == quote && s->progress == ONE_QUOTE) {
        s->progress = TWO_QUOTES;
    } else {
        s->progress = c == '\\' ? ESCAPED : NO_PROGRESS;
        if (!triple && (c == quote || (quote != '`' && (c == '\r' || c == '\n')))) s->mode = CODE;
    }
}

static inline void scan_byte(SyntaxState *s, uint8_t c) {
    // A CRLF pair acts as one line break even when the two bytes are in different tokens.
    int crlf = s->after_cr && c == '\n';
    s->after_cr = c == '\r';
    if (crlf) return;

    line(s, c);
    switch (s->mode) {
    case CODE: code(s, c); break;
    case SLASH:
        if (c == '/') {
            s->mode = LINE_COMMENT;
        } else if (c == '*') {
            s->mode = BLOCK_COMMENT;
        } else {
            s->mode = CODE;
            code(s, c);
        }
        break;
    case LINE_COMMENT:
        if (c == '\n' || c == '\r') s->mode = CODE;
        break;
    case BLOCK_COMMENT:
        if (s->progress && c == '/') s->mode = CODE;
        s->progress = c == '*';
        break;
    case SINGLE: quoted(s, c, '\'', 0); break;
    case DOUBLE: quoted(s, c, '"', 0); break;
    case BACKTICK: quoted(s, c, '`', 0); break;
    case TRIPLE_SINGLE: quoted(s, c, '\'', 1); break;
    case TRIPLE_DOUBLE: quoted(s, c, '"', 1); break;
    }
}

static inline int64_t feature(const SyntaxState *s) {
    uint32_t row = 0;
    for (int kind = 0; kind < 3; ++kind) {
        unsigned depth = s->depth[kind] < 7 ? s->depth[kind] : 7;
        row |= depth << (3 * kind);
    }
    unsigned indent = s->indent < 31 ? s->indent : 31;
    row |= indent << 9 | (unsigned)s->in_body << 14 | (unsigned)s->mode << 15 | (unsigned)s->progress << 19;
    row ^= row >> 16;
    row *= UINT32_C(0x7feb352d);
    row ^= row >> 15;
    row *= UINT32_C(0x846ca68b);
    row ^= row >> 16;
    return row & 511;
}

int syntax_scan(const int64_t *tokens, size_t batch, size_t length, const uint8_t *pieces,
                const uint8_t *offsets, size_t vocab, int64_t bos, int64_t *rows, void *stream) {
    if (!length) return 0;
    for (size_t b = 0; b < batch; ++b) {
        SyntaxState s = {0};
        if (stream) memcpy(&s, stream, sizeof(s));
        for (size_t t = 0; t < length; ++t) {
            int64_t token = *tokens++;
            if ((uint64_t)token >= vocab) return -1;
            if (token == bos) {
                s = (SyntaxState){0};
            } else {
                uint32_t start, end;
                memcpy(&start, offsets + token * sizeof(start), sizeof(start));
                memcpy(&end, offsets + (token + 1) * sizeof(end), sizeof(end));
                for (uint32_t i = start; i < end; ++i) scan_byte(&s, pieces[i]);
            }
            *rows++ = feature(&s);
        }
        if (stream) memcpy(stream, &s, sizeof(s));
    }
    return 0;
}
