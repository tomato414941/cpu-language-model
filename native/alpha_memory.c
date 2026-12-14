#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ALPHA_OK            0
#define ALPHA_ERR_INVALID   1
#define ALPHA_ERR_OVERFLOW  2
#define ALPHA_ERR_NOMEM     3
#define ALPHA_ERR_TOKEN_OOB 4

#define MTF_CAP 16
#define VAR_SLOT_NEW MTF_CAP
#define IDENT_MAX_LEN 63
#define IDENT_MAX_TOKS 16
#define HIST_CAP 8
#define TABLE_K 8
#define TABLE_ORDERS 5
#define ALPHA_CHANNELS 7
#define EMPTY_SCORE 255
#define STEPS_PER_HALVING 16.0
#define MAX_SPARSE_CANDS (TABLE_ORDERS * TABLE_K + MTF_CAP)

enum {
    ALPHA_CH_NONE = -1,
    ALPHA_CH_TRIE_UNAMBIG = 5,
    ALPHA_CH_TRIE_AMBIG = 6,
};

_Static_assert(ALPHA_CH_TRIE_AMBIG < ALPHA_CHANNELS, "trie channel index exceeds ALPHA_CHANNELS");

#define TOK_PURE_ID 0
#define TOK_SPACE_ID 1
#define TOK_OTHER 2

static const uint64_t HASH_PRIME    = UINT64_C(0x9E3779B97F4A7C15);
static const uint64_t HASH_MIX      = UINT64_C(0xC2B2AE3D27D4EB4F);
static const uint64_t HASH_LOW35    = (UINT64_C(1) << 35) - UINT64_C(1);
static const uint64_t HASH_KEY_MASK = ~UINT64_C(0xFFFF);

static const double PRIOR_ORDER_W[TABLE_ORDERS] = {0.05, 0.15, 0.25, 0.27, 0.28};

static inline uint64_t mix_hash(uint64_t h) {
    h *= HASH_MIX;
    h ^= (h >> 29) & HASH_LOW35;
    h *= HASH_PRIME;
    return h & HASH_KEY_MASK;
}

static inline uint64_t hash_history(const uint16_t *hist, int len) {
    uint64_t h = 0;
    for (int back = 0; back < len; ++back) {
        h = h * HASH_PRIME + (uint64_t)(hist[len - 1 - back] + 1u);
    }
    return mix_hash(h);
}

static inline uint64_t fnv1a(const uint8_t *s, uint8_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (uint8_t i = 0; i < len; ++i) {
        h ^= (uint64_t)s[i];
        h *= UINT64_C(1099511628211);
    }
    return h ? h : UINT64_C(1);
}

#define KW_TABLE_SIZE 2048

static const char *EXCLUDED_WORDS[] = {
    "if", "else", "elif", "elsif", "for", "foreach", "while", "do", "switch", "case", "default",
    "break", "continue", "return", "yield", "pass", "goto", "try", "catch", "except", "finally",
    "throw", "throws", "raise", "with", "as", "from", "import", "export", "package", "module",
    "include", "using", "namespace", "def", "fn", "func", "function", "lambda", "class", "struct",
    "enum", "union", "interface", "trait", "impl", "type", "typedef", "typename", "let", "var",
    "const", "val", "mut", "static", "extern", "public", "private", "protected", "internal",
    "final", "abstract", "virtual", "override", "async", "await", "inline", "register", "volatile",
    "constexpr", "noexcept", "new", "delete", "sizeof", "typeof", "instanceof", "in", "is", "not",
    "and", "or", "xor", "ref", "out", "move", "pub", "crate", "super", "self", "this", "Self",
    "match", "where", "loop", "unsafe", "dyn", "box", "defer", "go", "chan", "select",
    "fallthrough", "then", "fi", "done", "esac", "local", "unset", "echo", "end", "begin",
    "rescue", "ensure", "unless", "until", "when", "global", "nonlocal", "assert", "del",
    "extends", "implements", "sealed", "readonly", "synchronized", "transient", "native",
    "template", "operator", "friend", "explicit", "mutable", "nullptr", "NULL", "null", "nil",
    "None", "True", "False", "true", "false", "NaN", "Infinity", "undefined", "auto", "guard",
    "protocol", "extension", "associatedtype", "fileprivate", "open", "inout", "throws", "rethrows",
    "require", "require_once", "include_once", "declare", "callable", "mixed", "never",
    "void", "bool", "boolean", "byte", "sbyte", "char", "wchar_t", "short", "int", "long",
    "float", "double", "decimal", "signed", "unsigned", "size_t", "ssize_t", "ptrdiff_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "intptr_t", "uintptr_t", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32",
    "u64", "u128", "usize", "f32", "f64", "str", "string", "String", "Int", "Double", "Float",
    "Bool", "Char", "Integer", "Long", "Short", "Byte", "Boolean", "Character", "Number",
    "Vec", "Option", "Result", "Some", "Ok", "Err", "Box", "Arc", "Rc", "HashMap", "HashSet",
    "BTreeMap", "BTreeSet", "List", "Dict", "Set", "Tuple", "Any", "Optional", "Union", "Callable",
    "Iterator", "Iterable", "Sequence", "Mapping", "object", "Object", "Array", "Map", "Promise",
    "Error", "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError",
    "vector", "deque", "queue", "stack", "pair", "tuple", "unordered_map", "unordered_set",
    "shared_ptr", "unique_ptr", "make_shared", "make_unique", "endl", "cout", "cin", "cerr",
    "print", "println", "printf", "fprintf", "sprintf", "snprintf", "scanf", "puts", "putchar",
    "len", "length", "size", "append", "push", "pop", "range", "enumerate", "zip", "map", "filter",
    "sorted", "reversed", "sum", "min", "max", "abs", "round", "pow", "divmod", "all", "any",
    "ord", "chr", "hex", "bin", "oct", "hash", "iter", "next", "close", "read", "write", "input",
    "format", "repr", "isinstance", "issubclass", "hasattr", "getattr", "setattr", "delattr",
    "malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset", "memcmp", "strlen",
    "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "qsort", "bsearch", "exit", "abort",
    "sqrt", "floor", "ceil", "sin", "cos", "tan", "log", "exp", "fabs",
    "std", "math", "sys", "os", "re", "json", "io", "fmt", "time", "typing", "collections",
    "itertools", "functools", "heapq", "bisect", "random", "copy", "pathlib", "dataclasses",
    "System", "Math", "Arrays", "Collections", "Console", "window", "document", "console",
    "main", "argc", "argv", "args", "kwargs",
    "the", "that", "this", "these", "those", "are", "was", "were", "been", "being",
    "have", "has", "had", "can", "could", "will", "would", "shall", "should", "may", "might",
    "must", "into", "onto", "over", "under", "between", "through", "during", "before", "after",
    "above", "below", "about", "against", "than", "also", "only", "just", "more", "most",
    "some", "such", "very", "each", "every", "both", "few", "many", "much", "other", "another",
    "you", "they", "she", "its", "our", "your", "their", "them", "him", "her", "who", "whom",
    "which", "what", "whose", "why", "how", "there", "here", "Write", "Given", "Find", "Return",
    "Problem", "Solution", "Task", "Example", "Input", "Output", "Note", "Answer",
    "Therefore", "However", "Because", "Since", "Thus", "Hence", "Python", "Rust", "Java",
    "python", "rust", "java", "javascript", "typescript", "cpp", "csharp", "bash", "shell",
    "ruby", "swift", "php", "scala", "haskell", "matlab", "kotlin", "perl", "lua", "dart",
    "julia", "ocaml", "elixir", "erlang", "clojure", "json", "yaml", "xml", "html", "css", "sql",
    NULL
};

static const char *BINDER_WORDS[] = {
    "def", "fn", "func", "function", "for", "foreach", "in", "let", "var", "const", "val", "mut",
    "if", "elif", "elsif", "while", "return", "yield", "as", "with", "except", "catch", "case",
    "int", "long", "short", "char", "float", "double", "bool", "boolean", "byte", "void",
    "auto", "unsigned", "signed", "size_t", "ssize_t", "uint8_t", "uint16_t", "uint32_t",
    "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "i32", "i64", "u32", "u64", "usize",
    "f32", "f64", "string", "String", "str", "local", "static", "final", "ref", "out", "inout",
    "and", "or", "not", "is", "typeof", "sizeof", "delete", "del", "assert", "raise", "throw",
    NULL
};

_Static_assert((KW_TABLE_SIZE & (KW_TABLE_SIZE - 1)) == 0, "KW_TABLE_SIZE must be a power of 2");
_Static_assert(
    KW_TABLE_SIZE >= 3 * ((sizeof(EXCLUDED_WORDS) / sizeof(EXCLUDED_WORDS[0]) - 1) +
                          (sizeof(BINDER_WORDS) / sizeof(BINDER_WORDS[0]) - 1)),
    "KW_TABLE_SIZE must hold at least 3x keyword entries"
);

typedef struct {
    const char *word;
    uint8_t len;
    uint64_t hash;
    uint8_t is_excluded;
    uint8_t is_binder;
} KwSlot;

static double SCORE_LUT[256];
static KwSlot KW_TABLE[KW_TABLE_SIZE];
static pthread_once_t ALPHA_TABLES_ONCE = PTHREAD_ONCE_INIT;

static void kw_insert(const char *w, uint8_t is_ex, uint8_t is_bi) {
    uint8_t len = (uint8_t)strlen(w);
    uint64_t h = fnv1a((const uint8_t *)w, len);
    uint32_t idx = (uint32_t)(h & (KW_TABLE_SIZE - 1));
    while (KW_TABLE[idx].word != NULL) {
        if (KW_TABLE[idx].hash == h && KW_TABLE[idx].len == len &&
            memcmp(KW_TABLE[idx].word, w, len) == 0) {
            KW_TABLE[idx].is_excluded |= is_ex;
            KW_TABLE[idx].is_binder |= is_bi;
            return;
        }
        idx = (idx + 1u) & (KW_TABLE_SIZE - 1u);
    }
    KW_TABLE[idx].word = w;
    KW_TABLE[idx].len = len;
    KW_TABLE[idx].hash = h;
    KW_TABLE[idx].is_excluded = is_ex;
    KW_TABLE[idx].is_binder = is_bi;
}

static void init_alpha_tables_once(void) {
    for (int i = 0; i < 255; ++i) {
        SCORE_LUT[i] = pow(2.0, -((double)i) / STEPS_PER_HALVING);
    }
    SCORE_LUT[EMPTY_SCORE] = 0.0;

    memset(KW_TABLE, 0, sizeof(KW_TABLE));
    for (int i = 0; EXCLUDED_WORDS[i] != NULL; ++i) {
        kw_insert(EXCLUDED_WORDS[i], 1, 0);
    }
    for (int i = 0; BINDER_WORDS[i] != NULL; ++i) {
        kw_insert(BINDER_WORDS[i], 0, 1);
    }
}

static inline void ensure_alpha_tables_init(void) {
    pthread_once(&ALPHA_TABLES_ONCE, init_alpha_tables_once);
}

static inline void kw_lookup(const uint8_t *s, uint8_t len, uint64_t h,
                             uint8_t *is_ex, uint8_t *is_bi) {
    uint32_t idx = (uint32_t)(h & (KW_TABLE_SIZE - 1u));
    while (KW_TABLE[idx].word != NULL) {
        if (KW_TABLE[idx].hash == h && KW_TABLE[idx].len == len &&
            memcmp(KW_TABLE[idx].word, s, len) == 0) {
            *is_ex = KW_TABLE[idx].is_excluded;
            *is_bi = KW_TABLE[idx].is_binder;
            return;
        }
        idx = (idx + 1u) & (KW_TABLE_SIZE - 1u);
    }
    *is_ex = 0;
    *is_bi = 0;
}

typedef struct {
    const uint8_t *pieces;
    const uint32_t *offsets;
    const uint8_t *tok_class;
    const uint8_t *tok_starts_id;
    const int32_t *strip_space_exact;
    const int32_t *bare_first_fb;
    const int32_t *add_space_exact;
    const int32_t *space_first_fb;
    int32_t vocab;
    int32_t bos;
} VocabInfo;

typedef struct {
    const uint64_t *keys[TABLE_ORDERS];
    const uint16_t *toks[TABLE_ORDERS];
    const uint8_t  *scores[TABLE_ORDERS];
    size_t          rows[TABLE_ORDERS];
} AlphaNgramTable;

static inline int validate_vocab_info(const VocabInfo *vi) {
    if (vi->vocab <= 0 || vi->vocab + 34 > 65535) {
        return ALPHA_ERR_INVALID;
    }
    if (vi->offsets == NULL || vi->tok_class == NULL || vi->tok_starts_id == NULL ||
        vi->strip_space_exact == NULL || vi->bare_first_fb == NULL ||
        vi->add_space_exact == NULL || vi->space_first_fb == NULL) {
        return ALPHA_ERR_INVALID;
    }
    if (vi->offsets[vi->vocab] > 0 && vi->pieces == NULL) {
        return ALPHA_ERR_INVALID;
    }
    return ALPHA_OK;
}

static inline int validate_ngram_table(const AlphaNgramTable *tbl) {
    for (int o = 0; o < TABLE_ORDERS; ++o) {
        if (tbl->rows[o] > 0) {
            if (tbl->keys[o] == NULL || tbl->toks[o] == NULL || tbl->scores[o] == NULL) {
                return ALPHA_ERR_INVALID;
            }
        }
    }
    return ALPHA_OK;
}

static inline int validate_weights(const double *weights7) {
    if (weights7 == NULL) {
        return ALPHA_ERR_INVALID;
    }
    double wsum = 0.0;
    for (int m = 0; m < ALPHA_CHANNELS; ++m) {
        double w = weights7[m];
        if (!isfinite(w) || w < 0.0) {
            return ALPHA_ERR_INVALID;
        }
        wsum += w;
    }
    if (!(wsum < 1.0)) {
        return ALPHA_ERR_INVALID;
    }
    return ALPHA_OK;
}

static inline int validate_gate_params(double prior, double rate, double logit_bound) {
    if (!isfinite(prior) || !isfinite(rate) || !isfinite(logit_bound)) {
        return ALPHA_ERR_INVALID;
    }
    if (rate < 0.0 || !(logit_bound > 0.0)) {
        return ALPHA_ERR_INVALID;
    }
    if (rate > 0.0) {
        if (!(prior > 0.0 && prior < 1.0)) {
            return ALPHA_ERR_INVALID;
        }
    } else {
        if (!(prior > 0.0 && prior <= 1.0)) {
            return ALPHA_ERR_INVALID;
        }
    }
    return ALPHA_OK;
}

enum AlphaMode {
    MODE_CODE, MODE_SLASH, MODE_LINE_COMMENT, MODE_BLOCK_COMMENT,
    MODE_SINGLE, MODE_DOUBLE, MODE_BACKTICK, MODE_TRIPLE_SINGLE, MODE_TRIPLE_DOUBLE,
};

enum AlphaProgress {
    NO_PROGRESS, ONE_QUOTE, TWO_QUOTES, ESCAPED,
};

enum AlphaQuotePrefix {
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
    uint8_t last_nonspace;
    uint8_t prev_nonspace;
    uint8_t fence_event;
    uint8_t seen_code_syntax;
} SyntaxState;

static inline int is_ascii_word(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline int is_ident_start(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline int is_ascii_space(uint8_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

static inline int is_code_punct(uint8_t c) {
    switch (c) {
    case '=': case '(': case '[': case '{': case ',': case ';': case ':':
    case '+': case '-': case '*': case '/': case '%': case '<': case '>':
    case '&': case '|': case '!': case '^': case '~': case '?':
        return 1;
    default:
        return 0;
    }
}

static inline void syntax_line(SyntaxState *s, uint8_t c) {
    if (c == '\n' || c == '\r') {
        s->indent = s->in_body = 0;
    } else if (!s->in_body) {
        if (c == ' ' || c == '\t') {
            unsigned next = c == ' ' ? s->indent + 1u : (s->indent + 8u) & ~7u;
            s->indent = next < 255u ? (uint8_t)next : 255u;
        } else {
            s->in_body = 1;
        }
    }
}

static inline void syntax_update_qp(SyntaxState *s, uint8_t c) {
    if (s->mode != MODE_CODE || !is_ascii_word(c)) {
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

static inline void syntax_code(SyntaxState *s, uint8_t c) {
    if (!s->in_body && !s->indent && c != ' ' && c != '\t' && c != '\r' && c != '\n'
        && c != ')' && c != ']' && c != '}') {
        memset(s->depth, 0, sizeof(s->depth));
    }
    switch (c) {
    case '(': if (s->depth[0] < UINT32_MAX) ++s->depth[0]; break;
    case ')': if (s->depth[0]) --s->depth[0]; break;
    case '[': if (s->depth[1] < UINT32_MAX) ++s->depth[1]; break;
    case ']': if (s->depth[1]) --s->depth[1]; break;
    case '{': if (s->depth[2] < UINT32_MAX) ++s->depth[2]; s->seen_code_syntax = 1; break;
    case '}': if (s->depth[2]) --s->depth[2]; s->seen_code_syntax = 1; break;
    case ';': s->seen_code_syntax = 1; break;
    case '#':
        if (!s->in_body || is_ascii_space(s->previous) || s->previous == ';')
            s->mode = MODE_LINE_COMMENT;
        break;
    case '/': s->mode = MODE_SLASH; break;
    case '\'':
        if (s->quote_prefix < QP_WORD) {
            s->mode = MODE_SINGLE;
            s->progress = ONE_QUOTE;
        }
        break;
    case '"': s->mode = MODE_DOUBLE; s->progress = ONE_QUOTE; break;
    case '`': s->mode = MODE_BACKTICK; s->progress = ONE_QUOTE; break;
    default: break;
    }
}

static inline void syntax_quoted(SyntaxState *s, uint8_t c, uint8_t quote, int triple) {
    if (s->progress == ESCAPED) {
        s->progress = NO_PROGRESS;
    } else if (triple && c == quote) {
        if (s->progress == TWO_QUOTES) {
            s->mode = MODE_CODE;
            s->progress = NO_PROGRESS;
        } else {
            ++s->progress;
        }
    } else if (!triple && s->progress == TWO_QUOTES) {
        s->progress = NO_PROGRESS;
        s->mode = MODE_CODE;
        if (c != quote) {
            syntax_code(s, c);
        } else if (quote != '`') {
            s->mode = (quote == '\'') ? MODE_TRIPLE_SINGLE : MODE_TRIPLE_DOUBLE;
        } else {
            s->fence_event = 1;
            s->seen_code_syntax = 1;
        }
    } else if (!triple && c == quote && s->progress == ONE_QUOTE) {
        s->progress = TWO_QUOTES;
    } else {
        s->progress = (c == '\\') ? ESCAPED : NO_PROGRESS;
        if (!triple && (c == quote || (quote != '`' && (c == '\r' || c == '\n'))))
            s->mode = MODE_CODE;
    }
}

static inline void syntax_scan_byte(SyntaxState *s, uint8_t c) {
    if (s->previous == '\r' && c == '\n') {
        s->previous = c;
        return;
    }
    switch (s->mode) {
    case MODE_CODE: syntax_code(s, c); break;
    case MODE_SLASH:
        if (c == '/') {
            s->mode = MODE_LINE_COMMENT;
        } else if (c == '*') {
            s->mode = MODE_BLOCK_COMMENT;
        } else {
            s->mode = MODE_CODE;
            syntax_code(s, c);
        }
        break;
    case MODE_LINE_COMMENT:
        if (c == '\n' || c == '\r') s->mode = MODE_CODE;
        break;
    case MODE_BLOCK_COMMENT:
        if (s->progress && c == '/') s->mode = MODE_CODE;
        s->progress = (uint8_t)(c == '*');
        break;
    case MODE_SINGLE: syntax_quoted(s, c, '\'', 0); break;
    case MODE_DOUBLE: syntax_quoted(s, c, '"', 0); break;
    case MODE_BACKTICK: syntax_quoted(s, c, '`', 0); break;
    case MODE_TRIPLE_SINGLE: syntax_quoted(s, c, '\'', 1); break;
    case MODE_TRIPLE_DOUBLE: syntax_quoted(s, c, '"', 1); break;
    default: break;
    }
    syntax_line(s, c);
    syntax_update_qp(s, c);
    if (!is_ascii_space(c)) {
        if (s->mode == MODE_CODE && (c == '=' || c == ':' || c == ';' || c == '{' || c == '}')) {
            if (s->last_nonspace == ':' && c == ':') s->seen_code_syntax = 1;
            if (s->last_nonspace == '-' && c == '>') s->seen_code_syntax = 1;
            if (s->last_nonspace == '=' && c == '=') s->seen_code_syntax = 1;
            if (s->last_nonspace == '!' && c == '=') s->seen_code_syntax = 1;
            if (s->last_nonspace == '+' && c == '=') s->seen_code_syntax = 1;
            if (s->last_nonspace == '-' && c == '=') s->seen_code_syntax = 1;
            if (s->last_nonspace == ')' && c == ':') s->seen_code_syntax = 1;
        }
        s->prev_nonspace = s->last_nonspace;
        s->last_nonspace = c;
    } else if (c == '\n' || c == '\r') {
        s->prev_nonspace = 0;
        s->last_nonspace = 0;
    }
    s->previous = c;
}

typedef struct {
    uint8_t name[IDENT_MAX_LEN + 1];
    uint8_t name_len;
    uint64_t hash;
    int32_t bare_toks[IDENT_MAX_TOKS];
    uint8_t bare_ends[IDENT_MAX_TOKS];
    uint8_t n_bare;
    int32_t space_toks[IDENT_MAX_TOKS];
    uint8_t space_ends[IDENT_MAX_TOKS];
    uint8_t n_space;
} VarEntry;

typedef struct {
    SyntaxState syn;
    VarEntry mtf[MTF_CAP];
    int mtf_len;

    uint16_t hist[HIST_CAP];
    int hist_len;

    int in_ident;
    int cur_had_space;
    int cur_excluded_prefix;
    int cur_syntax_triggered;
    uint8_t cur_name[IDENT_MAX_LEN + 1];
    uint8_t cur_name_len;
    int cur_overflow;
    int32_t cur_toks[IDENT_MAX_TOKS];
    uint8_t cur_ends[IDENT_MAX_TOKS];
    int cur_ntoks;

    int prev_was_binder_kw;

    double start_var_prior[MTF_CAP];
    int start_prior_valid;

    double last_var_prior[MTF_CAP];
    int last_prior_valid;
} AlphaState;

typedef struct {
    AlphaState alpha;
    double log_prior;
    double bias;
    double rate;
    double logit_bound;
    int use_hedge;
    double static_g;
} AlphaStreamState;

static inline void alpha_reset_all(AlphaState *st) {
    memset(st, 0, sizeof(*st));
}

static inline void alpha_reset_mtf_only(AlphaState *st) {
    st->mtf_len = 0;
    st->prev_was_binder_kw = 0;
    st->start_prior_valid = 0;
}

static inline void hist_push(uint16_t *hist, int *hist_len, uint16_t sym) {
    if (*hist_len < HIST_CAP) {
        hist[(*hist_len)++] = sym;
    } else {
        memmove(hist, hist + 1, (HIST_CAP - 1) * sizeof(uint16_t));
        hist[HIST_CAP - 1] = sym;
    }
}

static inline int mtf_find(const VarEntry *mtf, int mtf_len, const uint8_t *name, uint8_t len, uint64_t h) {
    for (int i = 0; i < mtf_len; ++i) {
        if (mtf[i].hash == h && mtf[i].name_len == len && memcmp(mtf[i].name, name, len) == 0) {
            return i;
        }
    }
    return -1;
}

static inline int has_code_shape(const uint8_t *s, uint8_t len) {
    int has_lower = 0, has_upper = 0;
    for (uint8_t i = 0; i < len; ++i) {
        if (s[i] == '_') return 1;
        if (s[i] >= 'a' && s[i] <= 'z') has_lower = 1;
        else if (s[i] >= 'A' && s[i] <= 'Z') has_upper = 1;
    }
    if (has_lower && has_upper) {
        for (uint8_t i = 1; i < len; ++i) {
            if (s[i] >= 'A' && s[i] <= 'Z') return 1;
        }
    }
    return 0;
}

static inline void fill_var_tokens(VarEntry *e, const VocabInfo *vi, int had_space,
                                   const int32_t *toks, const uint8_t *ends, int ntoks) {
    if (ntoks <= 0 || ntoks > IDENT_MAX_TOKS) return;
    if (had_space) {
        e->n_space = (uint8_t)ntoks;
        for (int i = 0; i < ntoks; ++i) {
            e->space_toks[i] = toks[i];
            e->space_ends[i] = ends[i];
        }
        int32_t t0 = toks[0];
        if (e->n_bare == 0) {
            int32_t exact = vi->strip_space_exact[t0];
            if (exact >= 0) {
                e->n_bare = (uint8_t)ntoks;
                e->bare_toks[0] = exact;
                e->bare_ends[0] = ends[0];
                for (int i = 1; i < ntoks; ++i) {
                    e->bare_toks[i] = toks[i];
                    e->bare_ends[i] = ends[i];
                }
            } else if (vi->bare_first_fb[t0] >= 0) {
                e->n_bare = 1;
                e->bare_toks[0] = vi->bare_first_fb[t0];
                uint32_t fb_len = vi->offsets[e->bare_toks[0] + 1] - vi->offsets[e->bare_toks[0]];
                e->bare_ends[0] = (fb_len <= 255u) ? (uint8_t)fb_len : 255u;
            }
        }
    } else {
        e->n_bare = (uint8_t)ntoks;
        for (int i = 0; i < ntoks; ++i) {
            e->bare_toks[i] = toks[i];
            e->bare_ends[i] = ends[i];
        }
        int32_t t0 = toks[0];
        if (e->n_space == 0) {
            int32_t exact = vi->add_space_exact[t0];
            if (exact >= 0) {
                e->n_space = (uint8_t)ntoks;
                e->space_toks[0] = exact;
                e->space_ends[0] = ends[0];
                for (int i = 1; i < ntoks; ++i) {
                    e->space_toks[i] = toks[i];
                    e->space_ends[i] = ends[i];
                }
            } else if (vi->space_first_fb[t0] >= 0) {
                e->n_space = 1;
                e->space_toks[0] = vi->space_first_fb[t0];
                uint32_t fb_len = vi->offsets[e->space_toks[0] + 1] - vi->offsets[e->space_toks[0]];
                e->space_ends[0] = (fb_len > 1u && fb_len <= 255u) ? (uint8_t)(fb_len - 1u) : 255u;
            }
        }
    }
}

static inline int classify_cur_ident(const AlphaState *st, uint64_t *out_hash, uint8_t *out_is_binder) {
    *out_is_binder = 0;
    *out_hash = 0;
    if (st->cur_overflow || st->cur_name_len == 0) return -1;
    if (!is_ident_start(st->cur_name[0])) return -1;

    uint64_t h = fnv1a(st->cur_name, st->cur_name_len);
    *out_hash = h;
    uint8_t is_ex = 0, is_bi = 0;
    kw_lookup(st->cur_name, st->cur_name_len, h, &is_ex, &is_bi);
    *out_is_binder = is_bi;
    if (is_ex) return -1;
    if (st->cur_excluded_prefix) return -1;

    int slot = mtf_find(st->mtf, st->mtf_len, st->cur_name, st->cur_name_len, h);
    if (slot >= 0) return slot;

    if (st->cur_syntax_triggered || has_code_shape(st->cur_name, st->cur_name_len)) {
        return VAR_SLOT_NEW;
    }
    return -1;
}

static inline void emit_sym(uint16_t sym, uint16_t *out_syms, size_t *out_len, size_t out_cap, int *overflow) {
    if (out_syms == NULL) return;
    if (*out_len < out_cap) {
        out_syms[(*out_len)++] = sym;
    } else if (overflow != NULL) {
        *overflow = 1;
    }
}

static inline void flush_ident(AlphaState *st, const VocabInfo *vi,
                               uint16_t *out_syms, size_t *out_len, size_t out_cap, int *overflow) {
    if (!st->in_ident) return;

    uint64_t h = 0;
    uint8_t is_bi = 0;
    int cls = classify_cur_ident(st, &h, &is_bi);

    if (cls >= 0) {
        uint16_t sym;
        int base = st->cur_had_space ? (vi->vocab + 17) : vi->vocab;
        if (cls < MTF_CAP) {
            sym = (uint16_t)(base + cls);
            VarEntry tmp = st->mtf[cls];
            fill_var_tokens(&tmp, vi, st->cur_had_space, st->cur_toks, st->cur_ends, st->cur_ntoks);
            if (cls > 0) {
                memmove(&st->mtf[1], &st->mtf[0], (size_t)cls * sizeof(VarEntry));
            }
            st->mtf[0] = tmp;
        } else {
            sym = (uint16_t)(base + VAR_SLOT_NEW);
            VarEntry ne;
            memset(&ne, 0, sizeof(ne));
            memcpy(ne.name, st->cur_name, st->cur_name_len);
            ne.name_len = st->cur_name_len;
            ne.hash = h;
            fill_var_tokens(&ne, vi, st->cur_had_space, st->cur_toks, st->cur_ends, st->cur_ntoks);
            int move_n = (st->mtf_len < MTF_CAP) ? st->mtf_len : (MTF_CAP - 1);
            if (move_n > 0) {
                memmove(&st->mtf[1], &st->mtf[0], (size_t)move_n * sizeof(VarEntry));
            }
            st->mtf[0] = ne;
            if (st->mtf_len < MTF_CAP) st->mtf_len++;
        }
        hist_push(st->hist, &st->hist_len, sym);
        emit_sym(sym, out_syms, out_len, out_cap, overflow);
        st->prev_was_binder_kw = 0;
    } else {
        for (int i = 0; i < st->cur_ntoks; ++i) {
            uint16_t tok = (uint16_t)st->cur_toks[i];
            hist_push(st->hist, &st->hist_len, tok);
            emit_sym(tok, out_syms, out_len, out_cap, overflow);
        }
        st->prev_was_binder_kw = is_bi ? 1 : 0;
        if (is_bi) st->syn.seen_code_syntax = 1;
    }

    st->in_ident = 0;
    st->cur_name_len = 0;
    st->cur_ntoks = 0;
    st->cur_overflow = 0;
    st->start_prior_valid = 0;
}

static inline void start_new_ident(AlphaState *st, const VocabInfo *vi, int32_t tok, int had_space) {
    uint8_t ln = st->syn.last_nonspace;
    uint8_t pn = st->syn.prev_nonspace;
    int excl = 0;
    if (ln == '.' || ln == '\\') excl = 1;
    else if (pn == '-' && ln == '>') excl = 1;
    else if (pn == ':' && ln == ':') excl = 1;

    int trig = 0;
    if (st->prev_was_binder_kw) trig = 1;
    else if (is_code_punct(ln)) trig = 1;
    else if (st->syn.indent >= 2) trig = 1;
    else if (st->syn.depth[0] > 0 || st->syn.depth[1] > 0 || st->syn.depth[2] > 0) trig = 1;
    else if (st->syn.seen_code_syntax) trig = 1;

    st->in_ident = 1;
    st->cur_had_space = had_space;
    st->cur_excluded_prefix = excl;
    st->cur_syntax_triggered = trig;
    st->cur_name_len = 0;
    st->cur_ntoks = 0;
    st->cur_overflow = 0;

    uint32_t s = vi->offsets[tok];
    uint32_t e = vi->offsets[tok + 1];
    uint32_t i = s;
    if (had_space && i < e) {
        syntax_scan_byte(&st->syn, vi->pieces[i]);
        ++i;
    }
    for (; i < e; ++i) {
        uint8_t c = vi->pieces[i];
        syntax_scan_byte(&st->syn, c);
        if (st->cur_name_len < IDENT_MAX_LEN) {
            st->cur_name[st->cur_name_len++] = c;
        } else {
            st->cur_overflow = 1;
        }
    }
    st->cur_toks[0] = tok;
    st->cur_ends[0] = st->cur_name_len;
    st->cur_ntoks = 1;
}

static inline void append_ident(AlphaState *st, const VocabInfo *vi, int32_t tok) {
    uint32_t s = vi->offsets[tok];
    uint32_t e = vi->offsets[tok + 1];
    for (uint32_t i = s; i < e; ++i) {
        uint8_t c = vi->pieces[i];
        syntax_scan_byte(&st->syn, c);
        if (st->cur_name_len < IDENT_MAX_LEN) {
            st->cur_name[st->cur_name_len++] = c;
        } else {
            st->cur_overflow = 1;
        }
    }
    if (st->cur_ntoks < IDENT_MAX_TOKS) {
        st->cur_toks[st->cur_ntoks] = tok;
        st->cur_ends[st->cur_ntoks] = st->cur_name_len;
        st->cur_ntoks++;
    } else {
        st->cur_overflow = 1;
    }
}

static inline void alpha_step_token(AlphaState *st, const VocabInfo *vi, int32_t tok,
                                    uint16_t *out_syms, size_t *out_len, size_t out_cap, int *overflow) {
    if (tok == vi->bos) {
        flush_ident(st, vi, out_syms, out_len, out_cap, overflow);
        alpha_reset_all(st);
        hist_push(st->hist, &st->hist_len, (uint16_t)tok);
        emit_sym((uint16_t)tok, out_syms, out_len, out_cap, overflow);
        return;
    }

    uint8_t cls = vi->tok_class[tok];
    if (st->syn.mode == MODE_CODE && cls == TOK_SPACE_ID) {
        flush_ident(st, vi, out_syms, out_len, out_cap, overflow);
        start_new_ident(st, vi, tok, 1);
    } else if (st->syn.mode == MODE_CODE && cls == TOK_PURE_ID) {
        if (st->in_ident) {
            append_ident(st, vi, tok);
        } else {
            start_new_ident(st, vi, tok, 0);
        }
    } else {
        flush_ident(st, vi, out_syms, out_len, out_cap, overflow);
        st->prev_was_binder_kw = 0;
        uint32_t s = vi->offsets[tok];
        uint32_t e = vi->offsets[tok + 1];
        st->syn.fence_event = 0;
        for (uint32_t i = s; i < e; ++i) {
            syntax_scan_byte(&st->syn, vi->pieces[i]);
        }
        if (st->syn.fence_event) {
            alpha_reset_mtf_only(st);
            st->syn.fence_event = 0;
        }
        hist_push(st->hist, &st->hist_len, (uint16_t)tok);
        emit_sym((uint16_t)tok, out_syms, out_len, out_cap, overflow);
    }
}

static inline ptrdiff_t table_bsearch(const uint64_t *keys, size_t n, uint64_t target) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint64_t v = keys[mid];
        if (v < target) lo = mid + 1;
        else if (v > target) hi = mid;
        else return (ptrdiff_t)mid;
    }
    return -1;
}

static inline int decode_row(const AlphaNgramTable *tbl, int order_idx, uint64_t key,
                             uint16_t out_tok[TABLE_K], double out_prob[TABLE_K]) {
    size_t n = tbl->rows[order_idx];
    if (n == 0) return 0;
    ptrdiff_t idx = table_bsearch(tbl->keys[order_idx], n, key);
    if (idx < 0) return 0;
    const uint16_t *tk = tbl->toks[order_idx] + (size_t)idx * TABLE_K;
    const uint8_t  *sc = tbl->scores[order_idx] + (size_t)idx * TABLE_K;
    int cnt = 0;
    double sum = 0.0;
    for (int j = 0; j < TABLE_K; ++j) {
        if (sc[j] == EMPTY_SCORE) break;
        double p = SCORE_LUT[sc[j]];
        out_tok[cnt] = tk[j];
        out_prob[cnt] = p;
        sum += p;
        cnt++;
    }
    if (sum > 1.0) {
        double inv = 1.0 / sum;
        for (int j = 0; j < cnt; ++j) out_prob[j] *= inv;
    }
    return cnt;
}

static inline void sparse_add_cand(
    int32_t *cand_tok, double *cand_wp, int *ncand, int32_t tok, double wp
) {
    if (!(wp > 0.0)) return;
    for (int i = 0; i < *ncand; ++i) {
        if (cand_tok[i] == tok) {
            cand_wp[i] += wp;
            return;
        }
    }
    int pos = *ncand;
    cand_tok[pos] = tok;
    cand_wp[pos] = wp;
    *ncand = pos + 1;
}

static inline double sparse_lookup_cand(
    const int32_t *cand_tok, const double *cand_wp, int ncand, int32_t tok
) {
    for (int i = 0; i < ncand; ++i) {
        if (cand_tok[i] == tok) return cand_wp[i];
    }
    return 0.0;
}

static inline double map_alpha_row_core(
    const uint16_t *ctok, const double *cprob, int cnt,
    const VarEntry *mtf, int mtf_len, const VocabInfo *vi,
    int require_non_id_start,
    int32_t target,
    double *out_ptarget,
    double *var_prior_acc,
    double prior_order_w,
    double cand_weight,
    int32_t *cand_tok,
    double *cand_wp,
    int *ncand
) {
    int32_t row_tok[TABLE_K];
    double  row_p[TABLE_K];
    int row_n = 0;
    double ssum = 0.0;

    int32_t bare_base = vi->vocab;
    int32_t bare_new  = vi->vocab + VAR_SLOT_NEW;
    int32_t sp_base   = bare_new + 1;
    int32_t sp_new    = sp_base + VAR_SLOT_NEW;

    for (int j = 0; j < cnt; ++j) {
        int32_t sym = (int32_t)ctok[j];
        double p = cprob[j];
        int32_t real_tok = -1;
        int var_slot = -1;

        if (sym < vi->vocab) {
            real_tok = sym;
        } else if (sym >= bare_base && sym < bare_new) {
            int k = sym - bare_base;
            if (k < mtf_len && mtf[k].n_bare > 0) {
                real_tok = mtf[k].bare_toks[0];
                var_slot = k;
            }
        } else if (sym >= sp_base && sym < sp_new) {
            int k = sym - sp_base;
            if (k < mtf_len && mtf[k].n_space > 0) {
                real_tok = mtf[k].space_toks[0];
                var_slot = k;
            }
        }

        if (real_tok < 0 || real_tok >= vi->vocab) continue;
        if (require_non_id_start && vi->tok_starts_id[real_tok]) continue;
        if (var_slot >= 0 && var_prior_acc != NULL) {
            var_prior_acc[var_slot] += prior_order_w * p;
        }

        row_tok[row_n] = real_tok;
        row_p[row_n] = p;
        row_n++;
        ssum += p;
    }

    if (ssum > 1.0) {
        double inv = 1.0 / ssum;
        for (int j = 0; j < row_n; ++j) row_p[j] *= inv;
        ssum = 1.0;
    }

    if (out_ptarget != NULL) {
        double pt = 0.0;
        if (target >= 0) {
            for (int j = 0; j < row_n; ++j) {
                if (row_tok[j] == target) pt += row_p[j];
            }
        }
        *out_ptarget = pt;
    }

    if (cand_tok != NULL && cand_weight > 0.0) {
        for (int j = 0; j < row_n; ++j) {
            sparse_add_cand(cand_tok, cand_wp, ncand, row_tok[j], cand_weight * row_p[j]);
        }
    }

    return ssum;
}

static inline int eval_prefix_trie_core(
    const AlphaState *st, const VocabInfo *vi,
    int32_t out_tok[MTF_CAP], double out_prob[MTF_CAP], int *out_ncand
) {
    *out_ncand = 0;
    if (!st->in_ident || st->cur_overflow || st->cur_name_len == 0 || st->cur_excluded_prefix) {
        return ALPHA_CH_NONE;
    }

    int exact_exists = 0;
    int ncand = 0;
    double wsum = 0.0;

    for (int k = 0; k < st->mtf_len; ++k) {
        const VarEntry *e = &st->mtf[k];
        if (e->name_len == st->cur_name_len &&
            memcmp(e->name, st->cur_name, st->cur_name_len) == 0) {
            exact_exists = 1;
            continue;
        }
        if (e->name_len <= st->cur_name_len) continue;
        if (memcmp(e->name, st->cur_name, st->cur_name_len) != 0) continue;

        const int32_t *toks = st->cur_had_space ? e->space_toks : e->bare_toks;
        const uint8_t *ends = st->cur_had_space ? e->space_ends : e->bare_ends;
        int ntoks = st->cur_had_space ? e->n_space : e->n_bare;

        int32_t next_tok = -1;
        for (int i = 0; i + 1 < ntoks; ++i) {
            if (ends[i] == st->cur_name_len) {
                next_tok = toks[i + 1];
                break;
            }
        }
        if (next_tok < 0) {
            const int32_t *otoks = st->cur_had_space ? e->bare_toks : e->space_toks;
            const uint8_t *oends = st->cur_had_space ? e->bare_ends : e->space_ends;
            int ontoks = st->cur_had_space ? e->n_bare : e->n_space;
            for (int i = 0; i + 1 < ontoks; ++i) {
                if (oends[i] == st->cur_name_len) {
                    next_tok = otoks[i + 1];
                    break;
                }
            }
        }
        if (next_tok < 0 || next_tok >= vi->vocab) continue;
        if (!vi->tok_starts_id[next_tok]) continue;

        double prior = st->start_prior_valid ? st->start_var_prior[k] : 0.0;
        double w = prior + 0.02 / (double)(k + 1);
        out_tok[ncand] = next_tok;
        out_prob[ncand] = w;
        wsum += w;
        ncand++;
    }

    if (ncand == 0 || !(wsum > 0.0)) return ALPHA_CH_NONE;

    double inv = 1.0 / wsum;
    for (int i = 0; i < ncand; ++i) {
        out_prob[i] *= inv;
    }
    *out_ncand = ncand;
    return exact_exists ? ALPHA_CH_TRIE_AMBIG : ALPHA_CH_TRIE_UNAMBIG;
}

static inline void alpha_advance_and_freeze_prior(AlphaState *st, const VocabInfo *vi, int32_t tok) {
    int was_in_ident = st->in_ident;
    alpha_step_token(st, vi, tok, NULL, NULL, 0, NULL);
    if (st->in_ident && (!was_in_ident || st->cur_ntoks == 1)) {
        if (st->last_prior_valid) {
            memcpy(st->start_var_prior, st->last_var_prior, sizeof(st->last_var_prior));
            st->start_prior_valid = 1;
        } else {
            memset(st->start_var_prior, 0, sizeof(st->start_var_prior));
            st->start_prior_valid = 0;
        }
    }
}

static inline void alpha_step_eval_sparse(
    AlphaState *st,
    const VocabInfo *vi,
    const AlphaNgramTable *tbl,
    int32_t tok,
    const double *weights7,
    int32_t cand_tok[MAX_SPARSE_CANDS],
    double cand_wp[MAX_SPARSE_CANDS],
    int *out_ncand,
    double *out_ws_unit
) {
    alpha_advance_and_freeze_prior(st, vi, tok);

    int ncand = 0;
    double ws_unit = 0.0;

    memset(st->last_var_prior, 0, sizeof(st->last_var_prior));
    st->last_prior_valid = 1;

    if (!st->in_ident) {
        for (int o = 0; o < TABLE_ORDERS; ++o) {
            int L = o + 1;
            if (st->hist_len < L) continue;
            int ok = 1;
            for (int b = 1; b < L; ++b) {
                if ((int32_t)st->hist[st->hist_len - b] == vi->bos) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) continue;
            uint64_t key = hash_history(st->hist + (st->hist_len - L), L);
            uint16_t ctok[TABLE_K];
            double cprob[TABLE_K];
            int cnt = decode_row(tbl, o, key, ctok, cprob);
            if (cnt > 0) {
                double w = weights7[o];
                double ssum = map_alpha_row_core(
                    ctok, cprob, cnt, st->mtf, st->mtf_len, vi,
                    0, -1, NULL, st->last_var_prior, PRIOR_ORDER_W[o],
                    w, cand_tok, cand_wp, &ncand
                );
                if (w > 0.0) ws_unit += w * ssum;
            }
        }
    } else {
        AlphaState tent = *st;
        flush_ident(&tent, vi, NULL, NULL, 0, NULL);

        for (int o = 0; o < TABLE_ORDERS; ++o) {
            int L = o + 1;
            if (tent.hist_len < L) continue;
            int ok = 1;
            for (int b = 1; b < L; ++b) {
                if ((int32_t)tent.hist[tent.hist_len - b] == vi->bos) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) continue;
            uint64_t key = hash_history(tent.hist + (tent.hist_len - L), L);
            uint16_t ctok[TABLE_K];
            double cprob[TABLE_K];
            int cnt = decode_row(tbl, o, key, ctok, cprob);
            if (cnt > 0) {
                double w = weights7[o];
                double ssum = map_alpha_row_core(
                    ctok, cprob, cnt, tent.mtf, tent.mtf_len, vi,
                    1, -1, NULL, st->last_var_prior, PRIOR_ORDER_W[o],
                    w, cand_tok, cand_wp, &ncand
                );
                if (w > 0.0) ws_unit += w * ssum;
            }
        }

        int32_t t_tok[MTF_CAP];
        double  t_prob[MTF_CAP];
        int t_n = 0;
        int ch = eval_prefix_trie_core(st, vi, t_tok, t_prob, &t_n);
        if (ch != ALPHA_CH_NONE) {
            double w = weights7[ch];
            if (w > 0.0) {
                ws_unit += w;
                for (int i = 0; i < t_n; ++i) {
                    sparse_add_cand(cand_tok, cand_wp, &ncand, t_tok[i], w * t_prob[i]);
                }
            }
        }
    }

    *out_ncand = ncand;
    *out_ws_unit = ws_unit;
}

static inline double logaddexp_d(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double m = (a > b) ? a : b;
    return m + log1p(exp(-fabs(a - b)));
}

static inline void alpha_stream_init_internal(AlphaStreamState *st, double prior, double rate, double logit_bound) {
    alpha_reset_all(&st->alpha);
    st->bias = 0.0;
    st->rate = rate;
    st->logit_bound = logit_bound;
    st->static_g = prior;
    if (rate > 0.0) {
        st->use_hedge = 1;
        st->log_prior = log(prior / (1.0 - prior));
    } else {
        st->use_hedge = 0;
        st->log_prior = 0.0;
    }
}

static inline double alpha_stream_gate(const AlphaStreamState *st) {
    if (!st->use_hedge) return st->static_g;
    double z = st->log_prior + st->bias;
    if (z > st->logit_bound) z = st->logit_bound;
    else if (z < -st->logit_bound) z = -st->logit_bound;
    return 1.0 / (1.0 + exp(-z));
}

static inline void alpha_compute_mix_scales(double g, double ws_unit, double *out_eff_g, double *out_ws, double *out_log_keep) {
    double raw_ws = g * ws_unit;
    double ws = raw_ws;
    double eff_g = g;
    if (ws > 1.0 - 1e-7) {
        ws = 1.0 - 1e-7;
        eff_g = (raw_ws > 0.0) ? (g * (ws / raw_ws)) : 0.0;
    } else if (!(ws > 0.0)) {
        ws = 0.0;
        eff_g = 0.0;
    }
    *out_eff_g = eff_g;
    *out_ws = ws;
    *out_log_keep = log1p(-ws);
}

static inline void alpha_hedge_update(
    AlphaStreamState *st,
    double g,
    double ws_unit,
    double wp_unit_f,
    double base_lp_f
) {
    if (!st->use_hedge) return;
    double ws_u = ws_unit;
    double wp_u = wp_unit_f;
    if (ws_u > 1.0 - 1e-7) {
        double scale = (1.0 - 1e-7) / ws_u;
        ws_u = 1.0 - 1e-7;
        wp_u *= scale;
    } else if (!(ws_u > 0.0)) {
        ws_u = 0.0;
        wp_u = 0.0;
    }
    double p_base = exp(base_lp_f);
    double p_alpha = (1.0 - ws_u) * p_base + wp_u;
    double p_mix = (1.0 - g) * p_base + g * p_alpha;
    if (p_mix > 0.0) {
        double share = (g * p_alpha) / p_mix;
        st->bias += st->rate * (share - g);
        double lo = -st->logit_bound - st->log_prior;
        double hi =  st->logit_bound - st->log_prior;
        if (st->bias > hi) st->bias = hi;
        else if (st->bias < lo) st->bias = lo;
    }
}

static inline void alpha_stream_step_full_vocab(
    AlphaStreamState *st,
    int32_t tok,
    int32_t following,
    const float *base_logp,
    const VocabInfo *vi,
    const AlphaNgramTable *tbl,
    const double *weights7,
    float *out_logp
) {
    if (tok == vi->bos) {
        st->bias = 0.0;
    }

    int32_t cand_tok[MAX_SPARSE_CANDS];
    double  cand_wp[MAX_SPARSE_CANDS];
    int ncand = 0;
    double ws_unit = 0.0;
    alpha_step_eval_sparse(&st->alpha, vi, tbl, tok, weights7, cand_tok, cand_wp, &ncand, &ws_unit);

    double g = alpha_stream_gate(st);

    double base_lp_f = 0.0;
    int do_hedge = (st->use_hedge && following >= 0 && following < vi->vocab && base_logp != NULL);
    if (do_hedge) {
        base_lp_f = (double)base_logp[following];
    }

    if (out_logp != NULL && base_logp != NULL) {
        double eff_g = 0.0, ws = 0.0, log_keep = 0.0;
        alpha_compute_mix_scales(g, ws_unit, &eff_g, &ws, &log_keep);
        if (!(ws > 0.0) || ncand == 0) {
            if (out_logp != base_logp) {
                memcpy(out_logp, base_logp, (size_t)vi->vocab * sizeof(float));
            }
        } else {
            double cand_base[MAX_SPARSE_CANDS];
            for (int i = 0; i < ncand; ++i) {
                cand_base[i] = (double)base_logp[cand_tok[i]];
            }
            for (int v = 0; v < vi->vocab; ++v) {
                out_logp[v] = (float)((double)base_logp[v] + log_keep);
            }
            for (int i = 0; i < ncand; ++i) {
                double wp = eff_g * cand_wp[i];
                if (wp > 0.0) {
                    out_logp[cand_tok[i]] = (float)logaddexp_d(cand_base[i] + log_keep, log(wp));
                }
            }
        }
    }

    if (do_hedge) {
        double wp_unit_f = sparse_lookup_cand(cand_tok, cand_wp, ncand, following);
        alpha_hedge_update(st, g, ws_unit, wp_unit_f, base_lp_f);
    }
}

int alpha_canonicalize_i64(
    const int64_t *tokens, size_t n,
    const uint8_t *pieces, const uint32_t *offsets,
    const uint8_t *tok_class, const uint8_t *tok_starts_id,
    const int32_t *strip_space_exact, const int32_t *bare_first_fb,
    const int32_t *add_space_exact, const int32_t *space_first_fb,
    int32_t vocab, int32_t bos,
    uint16_t *out_syms, size_t out_cap, size_t *out_len
) {
    ensure_alpha_tables_init();
    if (out_len == NULL) return ALPHA_ERR_INVALID;
    *out_len = 0;
    if (n > 0 && tokens == NULL) return ALPHA_ERR_INVALID;
    if (out_cap > 0 && out_syms == NULL) return ALPHA_ERR_INVALID;

    VocabInfo vi = {
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        vocab, bos
    };
    int rc = validate_vocab_info(&vi);
    if (rc != ALPHA_OK) return rc;

    for (size_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
    }
    if (n == 0) return ALPHA_OK;

    AlphaState st;
    alpha_reset_all(&st);
    size_t len = 0;
    int overflow = 0;
    for (size_t i = 0; i < n; ++i) {
        alpha_step_token(&st, &vi, (int32_t)tokens[i], out_syms, &len, out_cap, &overflow);
        if (overflow) return ALPHA_ERR_OVERFLOW;
    }
    flush_ident(&st, &vi, out_syms, &len, out_cap, &overflow);
    if (overflow) return ALPHA_ERR_OVERFLOW;
    *out_len = len;
    return ALPHA_OK;
}

size_t alpha_extract_ngram_pairs(
    const uint16_t *syms, size_t n, int32_t bos, int order, uint64_t *out_keys
) {
    if (order < 1 || order > TABLE_ORDERS || n < 2 || syms == NULL || out_keys == NULL) {
        return 0;
    }
    size_t filled = 0;
    size_t last_bos = 0;
    for (size_t t = 0; t + 1 < n; ++t) {
        if ((int32_t)syms[t] == bos) last_bos = t;
        size_t avail = t - last_bos + 1;
        if (avail < (size_t)order) continue;
        uint16_t target = syms[t + 1];
        if ((int32_t)target == bos) continue;
        uint64_t key = hash_history(syms + (t + 1 - (size_t)order), order);
        out_keys[filled++] = key | (uint64_t)target;
    }
    return filled;
}

size_t alpha_pack_top8_rows(
    const uint64_t *keys, const uint32_t *counts, size_t n_entries, uint32_t min_count,
    uint64_t *out_keys, uint16_t *out_toks, uint8_t *out_scores, uint32_t *out_row_counts,
    double *out_stats
) {
    if (n_entries == 0 || keys == NULL || counts == NULL) {
        if (out_stats != NULL) {
            out_stats[0] = 0.0;
            out_stats[1] = 0.0;
            out_stats[2] = 0.0;
        }
        return 0;
    }

    size_t nrows = 0;
    double kept_occ = 0.0;
    double ent_sum = 0.0;
    double all_occ = 0.0;

    size_t i = 0;
    while (i < n_entries) {
        uint64_t key = keys[i] & HASH_KEY_MASK;
        size_t j = i;
        uint64_t rtot = 0;
        while (j < n_entries && (keys[j] & HASH_KEY_MASK) == key) {
            rtot += (uint64_t)counts[j];
            j++;
        }
        all_occ += (double)rtot;
        if (rtot >= (uint64_t)min_count) {
            double c_log_c = 0.0;
            uint32_t top_c[TABLE_K];
            uint16_t top_t[TABLE_K];
            int nt = 0;
            for (size_t p = i; p < j; ++p) {
                uint32_t c = counts[p];
                uint16_t tk = (uint16_t)(keys[p] & UINT64_C(0xFFFF));
                if (c > 0) c_log_c += (double)c * log2((double)c);
                if (nt < TABLE_K || c > top_c[TABLE_K - 1] ||
                    (c == top_c[TABLE_K - 1] && tk < top_t[TABLE_K - 1])) {
                    int pos = (nt < TABLE_K) ? nt++ : (TABLE_K - 1);
                    while (pos > 0 && (c > top_c[pos - 1] || (c == top_c[pos - 1] && tk < top_t[pos - 1]))) {
                        top_c[pos] = top_c[pos - 1];
                        top_t[pos] = top_t[pos - 1];
                        pos--;
                    }
                    top_c[pos] = c;
                    top_t[pos] = tk;
                }
            }
            double dtot = (double)rtot;
            kept_occ += dtot;
            ent_sum += dtot * log2(dtot) - c_log_c;

            if (out_keys != NULL) {
                out_keys[nrows] = key;
                if (out_row_counts != NULL) {
                    out_row_counts[nrows] = (rtot > UINT32_MAX) ? UINT32_MAX : (uint32_t)rtot;
                }
                if (out_toks != NULL && out_scores != NULL) {
                    uint16_t *dst_t = out_toks + nrows * TABLE_K;
                    uint8_t  *dst_s = out_scores + nrows * TABLE_K;
                    for (int k = 0; k < TABLE_K; ++k) {
                        if (k < nt) {
                            double prob = (double)top_c[k] / dtot;
                            double qd = -STEPS_PER_HALVING * log2(prob);
                            int qi = (int)llround(qd);
                            if (qi < 0) qi = 0;
                            if (qi > 254) qi = 254;
                            dst_t[k] = top_t[k];
                            dst_s[k] = (uint8_t)qi;
                        } else {
                            dst_t[k] = 0;
                            dst_s[k] = EMPTY_SCORE;
                        }
                    }
                }
            }
            nrows++;
        }
        i = j;
    }

    if (out_stats != NULL) {
        out_stats[0] = kept_occ;
        out_stats[1] = (kept_occ > 0.0) ? (ent_sum / kept_occ) : 0.0;
        out_stats[2] = all_occ;
    }
    return nrows;
}

int alpha_scan_targets(
    const int64_t *idx, const int64_t *y, int B, int T,
    const uint8_t *pieces, const uint32_t *offsets,
    const uint8_t *tok_class, const uint8_t *tok_starts_id,
    const int32_t *strip_space_exact, const int32_t *bare_first_fb,
    const int32_t *add_space_exact, const int32_t *space_first_fb,
    int32_t vocab, int32_t bos,
    const uint64_t *k1, const uint16_t *t1, const uint8_t *s1, size_t r1,
    const uint64_t *k2, const uint16_t *t2, const uint8_t *s2, size_t r2,
    const uint64_t *k3, const uint16_t *t3, const uint8_t *s3, size_t r3,
    const uint64_t *k4, const uint16_t *t4, const uint8_t *s4, size_t r4,
    const uint64_t *k5, const uint16_t *t5, const uint8_t *s5, size_t r5,
    double *out_p_ch, double *out_s_ch
) {
    ensure_alpha_tables_init();
    if (B < 0 || T < 0) return ALPHA_ERR_INVALID;
    VocabInfo vi = {
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        vocab, bos
    };
    int rc = validate_vocab_info(&vi);
    if (rc != ALPHA_OK) return rc;

    AlphaNgramTable tbl = {
        {k1, k2, k3, k4, k5},
        {t1, t2, t3, t4, t5},
        {s1, s2, s3, s4, s5},
        {r1, r2, r3, r4, r5},
    };
    rc = validate_ngram_table(&tbl);
    if (rc != ALPHA_OK) return rc;

    if (B == 0 || T == 0) return ALPHA_OK;
    if (idx == NULL || out_p_ch == NULL || out_s_ch == NULL) return ALPHA_ERR_INVALID;
    if ((size_t)B > SIZE_MAX / (size_t)T) return ALPHA_ERR_OVERFLOW;
    size_t n_pos = (size_t)B * (size_t)T;
    if (n_pos > SIZE_MAX / (size_t)ALPHA_CHANNELS) return ALPHA_ERR_OVERFLOW;

    for (size_t i = 0; i < n_pos; ++i) {
        if (idx[i] < 0 || idx[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
    }

    #pragma omp parallel for schedule(static) if (B > 1)
    for (int b = 0; b < B; ++b) {
        const int64_t *row_x = idx + (size_t)b * (size_t)T;
        const int64_t *row_y = (y != NULL) ? (y + (size_t)b * (size_t)T) : NULL;
        AlphaState st;
        alpha_reset_all(&st);

        for (int t = 0; t < T; ++t) {
            alpha_advance_and_freeze_prior(&st, &vi, (int32_t)row_x[t]);

            int32_t tgt = -1;
            if (row_y != NULL && row_y[t] >= 0 && row_y[t] < (int64_t)vocab) {
                tgt = (int32_t)row_y[t];
            }

            size_t base_off = ((size_t)b * (size_t)T + (size_t)t) * (size_t)ALPHA_CHANNELS;
            for (int c = 0; c < ALPHA_CHANNELS; ++c) {
                out_p_ch[base_off + (size_t)c] = 0.0;
                out_s_ch[base_off + (size_t)c] = 0.0;
            }

            memset(st.last_var_prior, 0, sizeof(st.last_var_prior));
            st.last_prior_valid = 1;

            if (!st.in_ident) {
                for (int o = 0; o < TABLE_ORDERS; ++o) {
                    int L = o + 1;
                    if (st.hist_len < L) continue;
                    int ok = 1;
                    for (int k = 1; k < L; ++k) {
                        if ((int32_t)st.hist[st.hist_len - k] == bos) {
                            ok = 0;
                            break;
                        }
                    }
                    if (!ok) continue;
                    uint64_t key = hash_history(st.hist + (st.hist_len - L), L);
                    uint16_t ctok[TABLE_K];
                    double cprob[TABLE_K];
                    int cnt = decode_row(&tbl, o, key, ctok, cprob);
                    if (cnt > 0) {
                        double pt = 0.0;
                        double ssum = map_alpha_row_core(
                            ctok, cprob, cnt, st.mtf, st.mtf_len, &vi,
                            0, tgt, &pt, st.last_var_prior, PRIOR_ORDER_W[o],
                            0.0, NULL, NULL, NULL
                        );
                        out_p_ch[base_off + (size_t)o] = pt;
                        out_s_ch[base_off + (size_t)o] = ssum;
                    }
                }
            } else {
                AlphaState tent = st;
                flush_ident(&tent, &vi, NULL, NULL, 0, NULL);

                for (int o = 0; o < TABLE_ORDERS; ++o) {
                    int L = o + 1;
                    if (tent.hist_len < L) continue;
                    int ok = 1;
                    for (int k = 1; k < L; ++k) {
                        if ((int32_t)tent.hist[tent.hist_len - k] == bos) {
                            ok = 0;
                            break;
                        }
                    }
                    if (!ok) continue;
                    uint64_t key = hash_history(tent.hist + (tent.hist_len - L), L);
                    uint16_t ctok[TABLE_K];
                    double cprob[TABLE_K];
                    int cnt = decode_row(&tbl, o, key, ctok, cprob);
                    if (cnt > 0) {
                        double pt = 0.0;
                        double ssum = map_alpha_row_core(
                            ctok, cprob, cnt, tent.mtf, tent.mtf_len, &vi,
                            1, tgt, &pt, st.last_var_prior, PRIOR_ORDER_W[o],
                            0.0, NULL, NULL, NULL
                        );
                        out_p_ch[base_off + (size_t)o] = pt;
                        out_s_ch[base_off + (size_t)o] = ssum;
                    }
                }

                int32_t t_tok[MTF_CAP];
                double  t_prob[MTF_CAP];
                int t_n = 0;
                int ch = eval_prefix_trie_core(&st, &vi, t_tok, t_prob, &t_n);
                if (ch != ALPHA_CH_NONE) {
                    double pt = 0.0;
                    if (tgt >= 0) {
                        for (int i = 0; i < t_n; ++i) {
                            if (t_tok[i] == tgt) pt += t_prob[i];
                        }
                    }
                    out_p_ch[base_off + (size_t)ch] = pt;
                    out_s_ch[base_off + (size_t)ch] = 1.0;
                }
            }
        }
    }

    return ALPHA_OK;
}

int alpha_mix_logprobs(
    const int64_t *idx, const float *base_logp, const int64_t *following, int B, int T,
    const uint8_t *pieces, const uint32_t *offsets,
    const uint8_t *tok_class, const uint8_t *tok_starts_id,
    const int32_t *strip_space_exact, const int32_t *bare_first_fb,
    const int32_t *add_space_exact, const int32_t *space_first_fb,
    int32_t vocab, int32_t bos,
    const uint64_t *k1, const uint16_t *t1, const uint8_t *s1, size_t r1,
    const uint64_t *k2, const uint16_t *t2, const uint8_t *s2, size_t r2,
    const uint64_t *k3, const uint16_t *t3, const uint8_t *s3, size_t r3,
    const uint64_t *k4, const uint16_t *t4, const uint8_t *s4, size_t r4,
    const uint64_t *k5, const uint16_t *t5, const uint8_t *s5, size_t r5,
    const double *weights7, double prior, double rate, double logit_bound,
    float *out_logp
) {
    ensure_alpha_tables_init();
    if (B < 0 || T < 0) return ALPHA_ERR_INVALID;
    VocabInfo vi = {
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        vocab, bos
    };
    int rc = validate_vocab_info(&vi);
    if (rc != ALPHA_OK) return rc;

    AlphaNgramTable tbl = {
        {k1, k2, k3, k4, k5},
        {t1, t2, t3, t4, t5},
        {s1, s2, s3, s4, s5},
        {r1, r2, r3, r4, r5},
    };
    rc = validate_ngram_table(&tbl);
    if (rc != ALPHA_OK) return rc;
    rc = validate_weights(weights7);
    if (rc != ALPHA_OK) return rc;
    rc = validate_gate_params(prior, rate, logit_bound);
    if (rc != ALPHA_OK) return rc;

    if (B == 0 || T == 0) return ALPHA_OK;
    if (idx == NULL || base_logp == NULL || out_logp == NULL) return ALPHA_ERR_INVALID;
    if ((size_t)B > SIZE_MAX / (size_t)T) return ALPHA_ERR_OVERFLOW;
    size_t n_pos = (size_t)B * (size_t)T;
    size_t v_size = (size_t)vocab;
    if (n_pos > SIZE_MAX / v_size || (n_pos * v_size) > SIZE_MAX / sizeof(float)) {
        return ALPHA_ERR_OVERFLOW;
    }

    for (size_t i = 0; i < n_pos; ++i) {
        if (idx[i] < 0 || idx[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
        if (following != NULL && following[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
    }

    #pragma omp parallel for schedule(static) if (B > 1)
    for (int b = 0; b < B; ++b) {
        const int64_t *row_x = idx + (size_t)b * (size_t)T;
        const int64_t *row_f = (following != NULL) ? (following + (size_t)b * (size_t)T) : NULL;
        AlphaStreamState st;
        alpha_stream_init_internal(&st, prior, rate, logit_bound);

        for (int t = 0; t < T; ++t) {
            size_t at = (size_t)b * (size_t)T + (size_t)t;
            int32_t flw = (row_f != NULL && row_f[t] >= 0) ? (int32_t)row_f[t] : -1;
            alpha_stream_step_full_vocab(
                &st, (int32_t)row_x[t], flw,
                base_logp + at * v_size,
                &vi, &tbl, weights7,
                out_logp + at * v_size
            );
        }
    }

    return ALPHA_OK;
}

int alpha_mix_target_nll(
    const int64_t *idx, const int64_t *targets, const int64_t *following, const float *base_nll,
    int B, int T,
    const uint8_t *pieces, const uint32_t *offsets,
    const uint8_t *tok_class, const uint8_t *tok_starts_id,
    const int32_t *strip_space_exact, const int32_t *bare_first_fb,
    const int32_t *add_space_exact, const int32_t *space_first_fb,
    int32_t vocab, int32_t bos,
    const uint64_t *k1, const uint16_t *t1, const uint8_t *s1, size_t r1,
    const uint64_t *k2, const uint16_t *t2, const uint8_t *s2, size_t r2,
    const uint64_t *k3, const uint16_t *t3, const uint8_t *s3, size_t r3,
    const uint64_t *k4, const uint16_t *t4, const uint8_t *s4, size_t r4,
    const uint64_t *k5, const uint16_t *t5, const uint8_t *s5, size_t r5,
    const double *weights7, double prior, double rate, double logit_bound,
    float *out_nll
) {
    ensure_alpha_tables_init();
    if (B < 0 || T < 0) return ALPHA_ERR_INVALID;
    VocabInfo vi = {
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        vocab, bos
    };
    int rc = validate_vocab_info(&vi);
    if (rc != ALPHA_OK) return rc;

    AlphaNgramTable tbl = {
        {k1, k2, k3, k4, k5},
        {t1, t2, t3, t4, t5},
        {s1, s2, s3, s4, s5},
        {r1, r2, r3, r4, r5},
    };
    rc = validate_ngram_table(&tbl);
    if (rc != ALPHA_OK) return rc;
    rc = validate_weights(weights7);
    if (rc != ALPHA_OK) return rc;
    rc = validate_gate_params(prior, rate, logit_bound);
    if (rc != ALPHA_OK) return rc;

    if (B == 0 || T == 0) return ALPHA_OK;
    if (idx == NULL || targets == NULL || base_nll == NULL || out_nll == NULL) {
        return ALPHA_ERR_INVALID;
    }
    if ((size_t)B > SIZE_MAX / (size_t)T) return ALPHA_ERR_OVERFLOW;
    size_t n_pos = (size_t)B * (size_t)T;

    for (size_t i = 0; i < n_pos; ++i) {
        if (idx[i] < 0 || idx[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
        if (targets[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
        if (following != NULL && following[i] >= (int64_t)vocab) {
            return ALPHA_ERR_TOKEN_OOB;
        }
    }

    #pragma omp parallel for schedule(static) if (B > 1)
    for (int b = 0; b < B; ++b) {
        const int64_t *row_x = idx + (size_t)b * (size_t)T;
        const int64_t *row_y = targets + (size_t)b * (size_t)T;
        const int64_t *row_f = (following != NULL) ? (following + (size_t)b * (size_t)T) : NULL;
        AlphaStreamState st;
        alpha_stream_init_internal(&st, prior, rate, logit_bound);

        for (int t = 0; t < T; ++t) {
            size_t at = (size_t)b * (size_t)T + (size_t)t;
            int32_t tok = (int32_t)row_x[t];
            if (tok == bos) {
                st.bias = 0.0;
            }

            int32_t cand_tok[MAX_SPARSE_CANDS];
            double  cand_wp[MAX_SPARSE_CANDS];
            int ncand = 0;
            double ws_unit = 0.0;
            alpha_step_eval_sparse(&st.alpha, &vi, &tbl, tok, weights7, cand_tok, cand_wp, &ncand, &ws_unit);

            double g = alpha_stream_gate(&st);
            double base_lp = -(double)base_nll[at];

            if (row_y[t] >= 0) {
                int32_t tgt = (int32_t)row_y[t];
                double eff_g = 0.0, ws = 0.0, log_keep = 0.0;
                alpha_compute_mix_scales(g, ws_unit, &eff_g, &ws, &log_keep);
                if (!(ws > 0.0) || ncand == 0) {
                    out_nll[at] = base_nll[at];
                } else {
                    double wp_u = sparse_lookup_cand(cand_tok, cand_wp, ncand, tgt);
                    double wp = eff_g * wp_u;
                    double mixed_lp = (wp > 0.0)
                        ? logaddexp_d(base_lp + log_keep, log(wp))
                        : (base_lp + log_keep);
                    out_nll[at] = (float)(-mixed_lp);
                }
            } else {
                out_nll[at] = 0.0f;
            }

            if (st.use_hedge && row_f != NULL && row_f[t] >= 0) {
                int32_t flw = (int32_t)row_f[t];
                double wp_unit_f = sparse_lookup_cand(cand_tok, cand_wp, ncand, flw);
                alpha_hedge_update(&st, g, ws_unit, wp_unit_f, base_lp);
            }
        }
    }

    return ALPHA_OK;
}

size_t alpha_stream_sizeof(void) {
    return sizeof(AlphaStreamState);
}

int alpha_stream_init(void *state_buf, size_t state_bytes, double prior, double rate, double logit_bound) {
    ensure_alpha_tables_init();
    if (state_buf == NULL || state_bytes < sizeof(AlphaStreamState)) {
        return ALPHA_ERR_INVALID;
    }
    if (((uintptr_t)state_buf % _Alignof(AlphaStreamState)) != 0) {
        return ALPHA_ERR_INVALID;
    }
    int rc = validate_gate_params(prior, rate, logit_bound);
    if (rc != ALPHA_OK) return rc;

    alpha_stream_init_internal((AlphaStreamState *)state_buf, prior, rate, logit_bound);
    return ALPHA_OK;
}

int alpha_stream_step_mix(
    void *state_buf, size_t state_bytes, int64_t token, int64_t following,
    const float *base_logp,
    const uint8_t *pieces, const uint32_t *offsets,
    const uint8_t *tok_class, const uint8_t *tok_starts_id,
    const int32_t *strip_space_exact, const int32_t *bare_first_fb,
    const int32_t *add_space_exact, const int32_t *space_first_fb,
    int32_t vocab, int32_t bos,
    const uint64_t *k1, const uint16_t *t1, const uint8_t *s1, size_t r1,
    const uint64_t *k2, const uint16_t *t2, const uint8_t *s2, size_t r2,
    const uint64_t *k3, const uint16_t *t3, const uint8_t *s3, size_t r3,
    const uint64_t *k4, const uint16_t *t4, const uint8_t *s4, size_t r4,
    const uint64_t *k5, const uint16_t *t5, const uint8_t *s5, size_t r5,
    const double *weights7, float *out_logp
) {
    ensure_alpha_tables_init();
    if (state_buf == NULL || state_bytes < sizeof(AlphaStreamState)) {
        return ALPHA_ERR_INVALID;
    }
    if (((uintptr_t)state_buf % _Alignof(AlphaStreamState)) != 0) {
        return ALPHA_ERR_INVALID;
    }
    VocabInfo vi = {
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        vocab, bos
    };
    int rc = validate_vocab_info(&vi);
    if (rc != ALPHA_OK) return rc;

    AlphaNgramTable tbl = {
        {k1, k2, k3, k4, k5},
        {t1, t2, t3, t4, t5},
        {s1, s2, s3, s4, s5},
        {r1, r2, r3, r4, r5},
    };
    rc = validate_ngram_table(&tbl);
    if (rc != ALPHA_OK) return rc;
    rc = validate_weights(weights7);
    if (rc != ALPHA_OK) return rc;

    if (token < 0 || token >= (int64_t)vocab) {
        return ALPHA_ERR_TOKEN_OOB;
    }
    if (following >= (int64_t)vocab) {
        return ALPHA_ERR_TOKEN_OOB;
    }

    AlphaStreamState *st = (AlphaStreamState *)state_buf;
    if (out_logp != NULL && base_logp == NULL) {
        return ALPHA_ERR_INVALID;
    }
    if (st->use_hedge && following >= 0 && base_logp == NULL) {
        return ALPHA_ERR_INVALID;
    }

    int32_t flw = (following >= 0) ? (int32_t)following : -1;
    alpha_stream_step_full_vocab(st, (int32_t)token, flw, base_logp, &vi, &tbl, weights7, out_logp);
    return ALPHA_OK;
}

int alpha_stream_step_target(
    void *state_buf, size_t state_bytes, int64_t token, int64_t following,
    double base_following_logp,
    const uint8_t *pieces, const uint32_t *offsets,
    const uint8_t *tok_class, const uint8_t *tok_starts_id,
    const int32_t *strip_space_exact, const int32_t *bare_first_fb,
    const int32_t *add_space_exact, const int32_t *space_first_fb,
    int32_t vocab, int32_t bos,
    const uint64_t *k1, const uint16_t *t1, const uint8_t *s1, size_t r1,
    const uint64_t *k2, const uint16_t *t2, const uint8_t *s2, size_t r2,
    const uint64_t *k3, const uint16_t *t3, const uint8_t *s3, size_t r3,
    const uint64_t *k4, const uint16_t *t4, const uint8_t *s4, size_t r4,
    const uint64_t *k5, const uint16_t *t5, const uint8_t *s5, size_t r5,
    const double *weights7
) {
    ensure_alpha_tables_init();
    if (state_buf == NULL || state_bytes < sizeof(AlphaStreamState)) {
        return ALPHA_ERR_INVALID;
    }
    if (((uintptr_t)state_buf % _Alignof(AlphaStreamState)) != 0) {
        return ALPHA_ERR_INVALID;
    }
    VocabInfo vi = {
        pieces, offsets, tok_class, tok_starts_id,
        strip_space_exact, bare_first_fb, add_space_exact, space_first_fb,
        vocab, bos
    };
    int rc = validate_vocab_info(&vi);
    if (rc != ALPHA_OK) return rc;

    AlphaNgramTable tbl = {
        {k1, k2, k3, k4, k5},
        {t1, t2, t3, t4, t5},
        {s1, s2, s3, s4, s5},
        {r1, r2, r3, r4, r5},
    };
    rc = validate_ngram_table(&tbl);
    if (rc != ALPHA_OK) return rc;
    rc = validate_weights(weights7);
    if (rc != ALPHA_OK) return rc;

    if (token < 0 || token >= (int64_t)vocab) {
        return ALPHA_ERR_TOKEN_OOB;
    }
    if (following >= (int64_t)vocab) {
        return ALPHA_ERR_TOKEN_OOB;
    }

    AlphaStreamState *st = (AlphaStreamState *)state_buf;
    if (st->use_hedge && following >= 0) {
        if (isnan(base_following_logp) || (isinf(base_following_logp) && base_following_logp > 0.0)) {
            return ALPHA_ERR_INVALID;
        }
    }

    if ((int32_t)token == vi.bos) {
        st->bias = 0.0;
    }

    int32_t cand_tok[MAX_SPARSE_CANDS];
    double  cand_wp[MAX_SPARSE_CANDS];
    int ncand = 0;
    double ws_unit = 0.0;
    alpha_step_eval_sparse(&st->alpha, &vi, &tbl, (int32_t)token, weights7, cand_tok, cand_wp, &ncand, &ws_unit);

    if (st->use_hedge && following >= 0) {
        double g = alpha_stream_gate(st);
        double wp_unit_f = sparse_lookup_cand(cand_tok, cand_wp, ncand, (int32_t)following);
        alpha_hedge_update(st, g, ws_unit, wp_unit_f, base_following_logp);
    }
    return ALPHA_OK;
}
