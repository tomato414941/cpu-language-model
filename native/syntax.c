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

enum {
    DEPTH_BUCKETS = 8,
    INDENT_BUCKETS = 32,
    INDENT_OFFSET = 3 * DEPTH_BUCKETS,
    BODY_OFFSET = INDENT_OFFSET + INDENT_BUCKETS,
    MODE_OFFSET = BODY_OFFSET + 2,
    PROGRESS_OFFSET = MODE_OFFSET + TRIPLE_DOUBLE + 1,
    FEATURE_FIELDS = 7,
};

enum QuotePrefix {
    QP_NONE, QP_R, QP_BF, QP_DONE, QP_WORD,
};

typedef struct {
    uint32_t depth[3];
    uint8_t indent;
    uint8_t in_body;
    uint8_t mode;
    uint8_t progress;
    uint8_t previous;
    uint8_t quote_prefix;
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

static inline int ascii_word_byte(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline int ascii_space(uint8_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

static inline void update_quote_prefix(SyntaxState *s, uint8_t c) {
    if (s->mode != CODE || !ascii_word_byte(c)) {
        s->quote_prefix = QP_NONE;
        return;
    }
    uint8_t lo = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + ('a' - 'A')) : c;
    if (s->quote_prefix == QP_NONE) {
        if (lo == 'r') s->quote_prefix = QP_R;
        else if (lo == 'b' || lo == 'f') s->quote_prefix = QP_BF;
        else if (lo == 'u') s->quote_prefix = QP_DONE;
        else s->quote_prefix = QP_WORD;
    } else if ((s->quote_prefix == QP_R && (lo == 'b' || lo == 'f'))
               || (s->quote_prefix == QP_BF && lo == 'r')) {
        s->quote_prefix = QP_DONE;
    } else {
        s->quote_prefix = QP_WORD;
    }
}

static inline void code(SyntaxState *s, uint8_t c) {
    // Recover at the next unindented line while allowing a closer to continue the preceding line.
    if (!s->in_body && !s->indent && c != ' ' && c != '\t' && c != '\r' && c != '\n'
        && c != ')' && c != ']' && c != '}') {
        memset(s->depth, 0, sizeof(s->depth));
    }
    switch (c) {
    case '(': if (s->depth[0] < UINT32_MAX) ++s->depth[0]; break;
    case ')': if (s->depth[0]) --s->depth[0]; break;
    case '[': if (s->depth[1] < UINT32_MAX) ++s->depth[1]; break;
    case ']': if (s->depth[1]) --s->depth[1]; break;
    case '{': if (s->depth[2] < UINT32_MAX) ++s->depth[2]; break;
    case '}': if (s->depth[2]) --s->depth[2]; break;
    case '#':
        if (!s->in_body || ascii_space(s->previous) || s->previous == ';') s->mode = LINE_COMMENT;
        break;
    case '/': s->mode = SLASH; break;
    case '\'':
        if (s->quote_prefix < QP_WORD) {
            s->mode = SINGLE;
            s->progress = ONE_QUOTE;
        }
        break;
    case '"': s->mode = DOUBLE; s->progress = ONE_QUOTE; break;
    case '`': s->mode = BACKTICK; s->progress = ONE_QUOTE; break;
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
        // A third backtick completes a Markdown delimiter. Three single or double quotes open a string.
        s->progress = NO_PROGRESS;
        s->mode = CODE;
        if (c != quote) {
            code(s, c);
        } else if (quote != '`') {
            s->mode = quote == '\'' ? TRIPLE_SINGLE : TRIPLE_DOUBLE;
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
    if (s->previous == '\r' && c == '\n') {
        s->previous = c;
        return;
    }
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
    line(s, c);
    update_quote_prefix(s, c);
    s->previous = c;
}

static inline void features(const SyntaxState *s, int64_t *rows) {
    for (unsigned kind = 0; kind < 3; ++kind) {
        unsigned depth = s->depth[kind] < DEPTH_BUCKETS ? s->depth[kind] : DEPTH_BUCKETS - 1;
        rows[kind] = kind * DEPTH_BUCKETS + depth;
    }
    unsigned indent = s->indent < INDENT_BUCKETS ? s->indent : INDENT_BUCKETS - 1;
    rows[3] = INDENT_OFFSET + indent;
    rows[4] = BODY_OFFSET + s->in_body;
    rows[5] = MODE_OFFSET + s->mode;
    rows[6] = PROGRESS_OFFSET + s->progress;
}

int syntax_scan_v2(const int64_t *tokens, size_t batch, size_t length, const uint8_t *pieces,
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
            features(&s, rows);
            rows += FEATURE_FIELDS;
        }
        if (stream) memcpy(stream, &s, sizeof(s));
    }
    return 0;
}
