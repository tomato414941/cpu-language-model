// Native AVX2+FMA CPU kernels for hot non-GEMM ops in gpt.py.
//
// Thread-safety: zero mutable global state. Multi-threading uses OpenMP (sharing PyTorch's
// already-loaded libgomp.so.1 pool with zero thread-creation or oversubscription overhead)
// when num_threads > 1, and runs inline without entering OpenMP when num_threads <= 1.
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define OPS_OK 0
#define OPS_ERR_NOMEM 1
#define MAX_WORKERS 32
#define TILE_ROWS 64
#define PAR_MIN_FLOATS ((int64_t)65536)

typedef void (*range_fn_t)(int tid, int n_workers, int64_t begin, int64_t end, void *arg);

static int choose_workers(int64_t items, int64_t total_floats, int num_threads) {
    if (num_threads <= 1 || items <= 1 || total_floats < PAR_MIN_FLOATS) {
        return 1;
    }
    int nw = num_threads;
    if (nw > MAX_WORKERS) {
        nw = MAX_WORKERS;
    }
    if ((int64_t)nw > items) {
        nw = (int)items;
    }
    return nw;
}

static void run_parallel(int nw, int64_t items, range_fn_t fn, void *arg) {
    if (nw <= 1) {
        fn(0, 1, 0, items, arg);
        return;
    }
#pragma omp parallel num_threads(nw)
    {
        int tid = omp_get_thread_num();
        int n = omp_get_num_threads();
        int64_t base = items / n;
        int64_t rem = items % n;
        int64_t begin = (int64_t)tid * base + (tid < rem ? tid : rem);
        int64_t end = begin + base + (tid < rem ? 1 : 0);
        if (begin < end) {
            fn(tid, n, begin, end, arg);
        }
    }
}

static inline double hsum256_to_double(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m256d dsum = _mm256_add_pd(_mm256_cvtps_pd(lo), _mm256_cvtps_pd(hi));
    __m128d s0 = _mm256_castpd256_pd128(dsum);
    __m128d s1 = _mm256_extractf128_pd(dsum, 1);
    __m128d s = _mm_add_pd(s0, s1);
    return _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
}

static inline double hsum256d(__m256d v) {
    __m128d s0 = _mm256_castpd256_pd128(v);
    __m128d s1 = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(s0, s1);
    return _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
}

static inline void fmadd_f32_to_f64_pair(__m256 a, __m256 b, __m256d *acc_lo, __m256d *acc_hi) {
    __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a));
    __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a, 1));
    __m256d blo = _mm256_cvtps_pd(_mm256_castps256_ps128(b));
    __m256d bhi = _mm256_cvtps_pd(_mm256_extractf128_ps(b, 1));
    *acc_lo = _mm256_fmadd_pd(alo, blo, *acc_lo);
    *acc_hi = _mm256_fmadd_pd(ahi, bhi, *acc_hi);
}

static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.336544f);
    const __m256 sub_lo = _mm256_set1_ps(-104.0f);
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    // Keep x as second operand so NaN propagates cleanly through vmaxps/vminps.
    __m256 xc = _mm256_min_ps(hi, _mm256_max_ps(lo, x));
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

    __m256i ki = _mm256_cvtps_epi32(kf);
    __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));

    __m256 underflow = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    __m256 overflow = _mm256_cmp_ps(x, hi, _CMP_GT_OQ);
    res = _mm256_andnot_ps(underflow, res);
    res = _mm256_blendv_ps(res, _mm256_set1_ps(INFINITY), overflow);

    int subnormal = _mm256_movemask_ps(
        _mm256_and_ps(underflow, _mm256_cmp_ps(x, sub_lo, _CMP_GT_OQ))
    );
    if (__builtin_expect(subnormal != 0, 0)) {
        float vx[8], vr[8];
        _mm256_storeu_ps(vx, x);
        _mm256_storeu_ps(vr, res);
        for (int k = 0; k < 8; k++) {
            if (subnormal & (1 << k)) {
                vr[k] = expf(vx[k]);
            }
        }
        res = _mm256_loadu_ps(vr);
    }
    return res;
}

static inline __m256 fast_sigmoid_avx2(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    __m256 neg_abs = _mm256_or_ps(x, sign_mask);
    __m256 e = fast_exp_avx2(neg_abs);
    __m256 inv = _mm256_div_ps(one, _mm256_add_ps(one, e));
    __m256 neg_branch = _mm256_mul_ps(e, inv);
    __m256 is_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
    return _mm256_blendv_ps(inv, neg_branch, is_neg);
}

static inline float sigmoid_scalar(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline void flush_f32_to_f64(double *acc, const float *tile, int64_t C) {
    int64_t c = 0;
    for (; c + 8 <= C; c += 8) {
        __m256 vf = _mm256_loadu_ps(tile + c);
        __m128 lo = _mm256_castps256_ps128(vf);
        __m128 hi = _mm256_extractf128_ps(vf, 1);
        __m256d a0 = _mm256_add_pd(_mm256_loadu_pd(acc + c), _mm256_cvtps_pd(lo));
        __m256d a1 = _mm256_add_pd(_mm256_loadu_pd(acc + c + 4), _mm256_cvtps_pd(hi));
        _mm256_storeu_pd(acc + c, a0);
        _mm256_storeu_pd(acc + c + 4, a1);
    }
    for (; c < C; c++) {
        acc[c] += (double)tile[c];
    }
}

static inline void add_f32_to_f64_avx2(double *acc, __m256 vf) {
    __m128 lo = _mm256_castps256_ps128(vf);
    __m128 hi = _mm256_extractf128_ps(vf, 1);
    _mm256_storeu_pd(acc,     _mm256_add_pd(_mm256_loadu_pd(acc),     _mm256_cvtps_pd(lo)));
    _mm256_storeu_pd(acc + 4, _mm256_add_pd(_mm256_loadu_pd(acc + 4), _mm256_cvtps_pd(hi)));
}

static inline __m256 fast_tanh_avx2(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 ax = _mm256_andnot_ps(sign_mask, x);
    const __m256 sat_lo = _mm256_set1_ps(7.5f);
    const __m256 sat_hi = _mm256_set1_ps(9.1f);
    // Keep x as second operand so NaN propagates cleanly through vmaxps/vminps.
    const __m256 neg_hi = _mm256_set1_ps(-9.1f);
    __m256 xc = _mm256_min_ps(sat_hi, _mm256_max_ps(neg_hi, x));
    __m256 u = _mm256_mul_ps(xc, xc);

    // Exact [13/12] Pade approximant from Lambert's continued fraction for tanh(x).
    __m256 p = _mm256_set1_ps(1.264885555749117e-13f);
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(5.179706350792634e-10f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(3.2286836253274086e-07f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(6.625258799171843e-05f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(5.2173913043478265e-03f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.4666666666666667e-01f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.0f));

    __m256 q = _mm256_set1_ps(1.1510458557316966e-11f);
    q = _mm256_fmadd_ps(q, u, _mm256_set1_ps(1.5193805295658393e-08f));
    q = _mm256_fmadd_ps(q, u, _mm256_set1_ps(5.230467473030402e-06f));
    q = _mm256_fmadd_ps(q, u, _mm256_set1_ps(6.625258799171842e-04f));
    q = _mm256_fmadd_ps(q, u, _mm256_set1_ps(3.188405797101449e-02f));
    q = _mm256_fmadd_ps(q, u, _mm256_set1_ps(4.8e-01f));
    q = _mm256_fmadd_ps(q, u, _mm256_set1_ps(1.0f));

    __m256 res = _mm256_div_ps(_mm256_mul_ps(xc, p), q);
    const __m256 neg1 = _mm256_set1_ps(-1.0f);
    const __m256 pos1 = _mm256_set1_ps(1.0f);
    res = _mm256_min_ps(pos1, _mm256_max_ps(neg1, res));

    // Near FP32 saturation (7.5 < |x| < 9.1), evaluate exact tanhf so AVX2 lanes match
    // scalar tanhf and torch.tanh identically at boundaries such as |x| == 9.0.
    int near_sat = _mm256_movemask_ps(
        _mm256_and_ps(_mm256_cmp_ps(ax, sat_lo, _CMP_GT_OQ), _mm256_cmp_ps(ax, sat_hi, _CMP_LT_OQ))
    );
    if (__builtin_expect(near_sat != 0, 0)) {
        float vx[8], vr[8];
        _mm256_storeu_ps(vx, x);
        _mm256_storeu_ps(vr, res);
        for (int k = 0; k < 8; k++) {
            if (near_sat & (1 << k)) {
                vr[k] = tanhf(vx[k]);
            }
        }
        res = _mm256_loadu_ps(vr);
    }
    return res;
}

static inline __m256 lerp_avx2(__m256 a, __m256 b, __m256 w) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 diff = _mm256_sub_ps(b, a);
    __m256 mask = _mm256_cmp_ps(_mm256_andnot_ps(sign_mask, w), half, _CMP_LT_OQ);
    __m256 lo = _mm256_fmadd_ps(w, diff, a);
    __m256 hi = _mm256_fnmadd_ps(_mm256_sub_ps(one, w), diff, b);
    return _mm256_blendv_ps(hi, lo, mask);
}

static inline float lerp_scalar(float a, float b, float w) {
    float diff = b - a;
    return (fabsf(w) < 0.5f) ? (a + w * diff) : (b - (1.0f - w) * diff);
}

// ============================================================================
// 1. GatedState: s[t] = decay[t] * s[t - 1] + (1 - decay[t]) * values[t]
// ============================================================================

typedef struct {
    const float *values;
    const float *decay;
    float *states;
    int64_t T;
    int64_t C;
} GatedStateFwdArgs;

static void gated_state_fwd_worker(int tid, int nw, int64_t b0, int64_t b1, void *arg) {
    (void)tid;
    (void)nw;
    const GatedStateFwdArgs *a = (const GatedStateFwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t C = a->C;
    const int64_t row_stride = T * C;
    const __m256 one = _mm256_set1_ps(1.0f);

    for (int64_t b = b0; b < b1; b++) {
        const float *v_base = a->values + b * row_stride;
        const float *d_base = a->decay + b * row_stride;
        float *s_base = a->states + b * row_stride;

        // t = 0: s[0] = (1 - d[0]) * v[0]
        {
            int64_t c = 0;
            for (; c + 8 <= C; c += 8) {
                __m256 vd = _mm256_loadu_ps(d_base + c);
                __m256 vv = _mm256_loadu_ps(v_base + c);
                _mm256_storeu_ps(s_base + c, _mm256_mul_ps(_mm256_sub_ps(one, vd), vv));
            }
            for (; c < C; c++) {
                s_base[c] = (1.0f - d_base[c]) * v_base[c];
            }
        }

        // t = 1..T-1: sequential across time, AVX2 across channels (s[t-1] stays in L1).
        for (int64_t t = 1; t < T; t++) {
            const float *vt = v_base + t * C;
            const float *dt = d_base + t * C;
            const float *sp = s_base + (t - 1) * C;
            float *st = s_base + t * C;
            int64_t c = 0;
            for (; c + 32 <= C; c += 32) {
                __m256 d0 = _mm256_loadu_ps(dt + c);
                __m256 d1 = _mm256_loadu_ps(dt + c + 8);
                __m256 d2 = _mm256_loadu_ps(dt + c + 16);
                __m256 d3 = _mm256_loadu_ps(dt + c + 24);
                __m256 v0 = _mm256_loadu_ps(vt + c);
                __m256 v1 = _mm256_loadu_ps(vt + c + 8);
                __m256 v2 = _mm256_loadu_ps(vt + c + 16);
                __m256 v3 = _mm256_loadu_ps(vt + c + 24);
                __m256 p0 = _mm256_loadu_ps(sp + c);
                __m256 p1 = _mm256_loadu_ps(sp + c + 8);
                __m256 p2 = _mm256_loadu_ps(sp + c + 16);
                __m256 p3 = _mm256_loadu_ps(sp + c + 24);
                _mm256_storeu_ps(st + c,      _mm256_fmadd_ps(d0, p0, _mm256_mul_ps(_mm256_sub_ps(one, d0), v0)));
                _mm256_storeu_ps(st + c + 8,  _mm256_fmadd_ps(d1, p1, _mm256_mul_ps(_mm256_sub_ps(one, d1), v1)));
                _mm256_storeu_ps(st + c + 16, _mm256_fmadd_ps(d2, p2, _mm256_mul_ps(_mm256_sub_ps(one, d2), v2)));
                _mm256_storeu_ps(st + c + 24, _mm256_fmadd_ps(d3, p3, _mm256_mul_ps(_mm256_sub_ps(one, d3), v3)));
            }
            for (; c + 8 <= C; c += 8) {
                __m256 vd = _mm256_loadu_ps(dt + c);
                __m256 vv = _mm256_loadu_ps(vt + c);
                __m256 vp = _mm256_loadu_ps(sp + c);
                _mm256_storeu_ps(st + c, _mm256_fmadd_ps(vd, vp, _mm256_mul_ps(_mm256_sub_ps(one, vd), vv)));
            }
            for (; c < C; c++) {
                st[c] = dt[c] * sp[c] + (1.0f - dt[c]) * vt[c];
            }
        }
    }
}

void gated_state_fwd_f32(
    const float *values,
    const float *decay,
    float *states,
    int64_t B,
    int64_t T,
    int64_t C,
    int num_threads
) {
    if (B <= 0 || T <= 0 || C <= 0) {
        return;
    }
    GatedStateFwdArgs args = {values, decay, states, T, C};
    int nw = choose_workers(B, B * T * C, num_threads);
    run_parallel(nw, B, gated_state_fwd_worker, &args);
}

typedef struct {
    const float *values;
    const float *decay;
    const float *states;
    const float *grad_out;
    float *grad_values;
    float *grad_decay;
    float *adj_buf;
    int64_t T;
    int64_t C;
} GatedStateBwdArgs;

static void gated_state_bwd_worker(int tid, int nw, int64_t b0, int64_t b1, void *arg) {
    (void)nw;
    const GatedStateBwdArgs *a = (const GatedStateBwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t C = a->C;
    const int64_t row_stride = T * C;
    float *adj = a->adj_buf + (int64_t)tid * C;
    const __m256 one = _mm256_set1_ps(1.0f);
    const int want_v = a->grad_values != NULL;
    const int want_d = a->grad_decay != NULL;

    for (int64_t b = b0; b < b1; b++) {
        const float *v_base = a->values + b * row_stride;
        const float *d_base = a->decay + b * row_stride;
        const float *s_base = a->states + b * row_stride;
        const float *go_base = a->grad_out + b * row_stride;
        float *gv_base = want_v ? (a->grad_values + b * row_stride) : NULL;
        float *gd_base = want_d ? (a->grad_decay + b * row_stride) : NULL;

        // t = T - 1
        {
            int64_t t = T - 1;
            const float *vt = v_base + t * C;
            const float *dt = d_base + t * C;
            const float *sp = (t > 0) ? (s_base + (t - 1) * C) : NULL;
            const float *got = go_base + t * C;
            float *gvt = want_v ? (gv_base + t * C) : NULL;
            float *gdt = want_d ? (gd_base + t * C) : NULL;
            int64_t c = 0;
            for (; c + 8 <= C; c += 8) {
                __m256 va = _mm256_loadu_ps(got + c);
                _mm256_storeu_ps(adj + c, va);
                if (want_v) {
                    __m256 vd = _mm256_loadu_ps(dt + c);
                    _mm256_storeu_ps(gvt + c, _mm256_mul_ps(_mm256_sub_ps(one, vd), va));
                }
                if (want_d) {
                    __m256 vp = sp ? _mm256_loadu_ps(sp + c) : _mm256_setzero_ps();
                    __m256 vv = _mm256_loadu_ps(vt + c);
                    _mm256_storeu_ps(gdt + c, _mm256_mul_ps(_mm256_sub_ps(vp, vv), va));
                }
            }
            for (; c < C; c++) {
                float fa = got[c];
                adj[c] = fa;
                if (want_v) {
                    gvt[c] = (1.0f - dt[c]) * fa;
                }
                if (want_d) {
                    float fp = sp ? sp[c] : 0.0f;
                    gdt[c] = (fp - vt[c]) * fa;
                }
            }
        }

        // t = T - 2 down to 1: fast path when both grads are requested.
        if (want_v && want_d) {
            for (int64_t t = T - 2; t >= 1; t--) {
                const float *vt = v_base + t * C;
                const float *dt = d_base + t * C;
                const float *dn = d_base + (t + 1) * C;
                const float *sp = s_base + (t - 1) * C;
                const float *got = go_base + t * C;
                float *gvt = gv_base + t * C;
                float *gdt = gd_base + t * C;
                int64_t c = 0;
                for (; c + 16 <= C; c += 16) {
                    __m256 a0 = _mm256_fmadd_ps(_mm256_loadu_ps(dn + c),     _mm256_loadu_ps(adj + c),     _mm256_loadu_ps(got + c));
                    __m256 a1 = _mm256_fmadd_ps(_mm256_loadu_ps(dn + c + 8), _mm256_loadu_ps(adj + c + 8), _mm256_loadu_ps(got + c + 8));
                    _mm256_storeu_ps(adj + c,     a0);
                    _mm256_storeu_ps(adj + c + 8, a1);
                    __m256 d0 = _mm256_loadu_ps(dt + c);
                    __m256 d1 = _mm256_loadu_ps(dt + c + 8);
                    _mm256_storeu_ps(gvt + c,     _mm256_mul_ps(_mm256_sub_ps(one, d0), a0));
                    _mm256_storeu_ps(gvt + c + 8, _mm256_mul_ps(_mm256_sub_ps(one, d1), a1));
                    _mm256_storeu_ps(gdt + c,     _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sp + c),     _mm256_loadu_ps(vt + c)),     a0));
                    _mm256_storeu_ps(gdt + c + 8, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sp + c + 8), _mm256_loadu_ps(vt + c + 8)), a1));
                }
                for (; c + 8 <= C; c += 8) {
                    __m256 va = _mm256_fmadd_ps(_mm256_loadu_ps(dn + c), _mm256_loadu_ps(adj + c), _mm256_loadu_ps(got + c));
                    _mm256_storeu_ps(adj + c, va);
                    __m256 vd = _mm256_loadu_ps(dt + c);
                    _mm256_storeu_ps(gvt + c, _mm256_mul_ps(_mm256_sub_ps(one, vd), va));
                    _mm256_storeu_ps(gdt + c, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sp + c), _mm256_loadu_ps(vt + c)), va));
                }
                for (; c < C; c++) {
                    float fa = dn[c] * adj[c] + got[c];
                    adj[c] = fa;
                    gvt[c] = (1.0f - dt[c]) * fa;
                    gdt[c] = (sp[c] - vt[c]) * fa;
                }
            }
        } else {
            for (int64_t t = T - 2; t >= 1; t--) {
                const float *vt = v_base + t * C;
                const float *dt = d_base + t * C;
                const float *dn = d_base + (t + 1) * C;
                const float *sp = s_base + (t - 1) * C;
                const float *got = go_base + t * C;
                float *gvt = want_v ? (gv_base + t * C) : NULL;
                float *gdt = want_d ? (gd_base + t * C) : NULL;
                int64_t c = 0;
                for (; c + 8 <= C; c += 8) {
                    __m256 va = _mm256_fmadd_ps(_mm256_loadu_ps(dn + c), _mm256_loadu_ps(adj + c), _mm256_loadu_ps(got + c));
                    _mm256_storeu_ps(adj + c, va);
                    if (want_v) {
                        __m256 vd = _mm256_loadu_ps(dt + c);
                        _mm256_storeu_ps(gvt + c, _mm256_mul_ps(_mm256_sub_ps(one, vd), va));
                    }
                    if (want_d) {
                        _mm256_storeu_ps(gdt + c, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sp + c), _mm256_loadu_ps(vt + c)), va));
                    }
                }
                for (; c < C; c++) {
                    float fa = dn[c] * adj[c] + got[c];
                    adj[c] = fa;
                    if (want_v) {
                        gvt[c] = (1.0f - dt[c]) * fa;
                    }
                    if (want_d) {
                        gdt[c] = (sp[c] - vt[c]) * fa;
                    }
                }
            }
        }

        // t = 0 (only when T >= 2; T == 1 was handled above)
        if (T >= 2) {
            const float *vt = v_base;
            const float *dt = d_base;
            const float *dn = d_base + C;
            const float *got = go_base;
            float *gvt = want_v ? gv_base : NULL;
            float *gdt = want_d ? gd_base : NULL;
            const __m256 zero = _mm256_setzero_ps();
            int64_t c = 0;
            for (; c + 8 <= C; c += 8) {
                __m256 va = _mm256_fmadd_ps(_mm256_loadu_ps(dn + c), _mm256_loadu_ps(adj + c), _mm256_loadu_ps(got + c));
                if (want_v) {
                    __m256 vd = _mm256_loadu_ps(dt + c);
                    _mm256_storeu_ps(gvt + c, _mm256_mul_ps(_mm256_sub_ps(one, vd), va));
                }
                if (want_d) {
                    _mm256_storeu_ps(gdt + c, _mm256_mul_ps(_mm256_sub_ps(zero, _mm256_loadu_ps(vt + c)), va));
                }
            }
            for (; c < C; c++) {
                float fa = dn[c] * adj[c] + got[c];
                if (want_v) {
                    gvt[c] = (1.0f - dt[c]) * fa;
                }
                if (want_d) {
                    gdt[c] = (-vt[c]) * fa;
                }
            }
        }
    }
}

int gated_state_bwd_f32(
    const float *values,
    const float *decay,
    const float *states,
    const float *grad_out,
    float *grad_values,
    float *grad_decay,
    int64_t B,
    int64_t T,
    int64_t C,
    int num_threads
) {
    if (B <= 0 || T <= 0 || C <= 0 || (!grad_values && !grad_decay)) {
        return OPS_OK;
    }
    int nw = choose_workers(B, B * T * C, num_threads);
    float stack_adj[4096];
    float *adj_buf = stack_adj;
    if ((int64_t)nw * C > 4096) {
        adj_buf = (float *)malloc((size_t)((int64_t)nw * C) * sizeof(float));
        if (!adj_buf) {
            return OPS_ERR_NOMEM;
        }
    }
    GatedStateBwdArgs args = {values, decay, states, grad_out, grad_values, grad_decay, adj_buf, T, C};
    run_parallel(nw, B, gated_state_bwd_worker, &args);
    if (adj_buf != stack_adj) {
        free(adj_buf);
    }
    return OPS_OK;
}

// ============================================================================
// 2. DynamicTanh: out = tanh(alpha * x) * weight + bias
// ============================================================================

typedef struct {
    const float *x;
    float alpha;
    const float *weight;
    const float *bias;
    float *out;
    int64_t C;
} DynamicTanhFwdArgs;

static void dynamic_tanh_fwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)tid;
    (void)nw;
    const DynamicTanhFwdArgs *a = (const DynamicTanhFwdArgs *)arg;
    const int64_t C = a->C;
    const float alpha = a->alpha;
    const __m256 valpha = _mm256_set1_ps(alpha);
    const float *w = a->weight;
    const float *b = a->bias;

    for (int64_t n = n0; n < n1; n++) {
        const float *xr = a->x + n * C;
        float *orow = a->out + n * C;
        int64_t c = 0;
        for (; c + 16 <= C; c += 16) {
            __m256 t0 = fast_tanh_avx2(_mm256_mul_ps(valpha, _mm256_loadu_ps(xr + c)));
            __m256 t1 = fast_tanh_avx2(_mm256_mul_ps(valpha, _mm256_loadu_ps(xr + c + 8)));
            _mm256_storeu_ps(orow + c,     _mm256_fmadd_ps(t0, _mm256_loadu_ps(w + c),     _mm256_loadu_ps(b + c)));
            _mm256_storeu_ps(orow + c + 8, _mm256_fmadd_ps(t1, _mm256_loadu_ps(w + c + 8), _mm256_loadu_ps(b + c + 8)));
        }
        for (; c + 8 <= C; c += 8) {
            __m256 t0 = fast_tanh_avx2(_mm256_mul_ps(valpha, _mm256_loadu_ps(xr + c)));
            _mm256_storeu_ps(orow + c, _mm256_fmadd_ps(t0, _mm256_loadu_ps(w + c), _mm256_loadu_ps(b + c)));
        }
        for (; c < C; c++) {
            float t = tanhf(alpha * xr[c]);
            orow[c] = t * w[c] + b[c];
        }
    }
}

void dynamic_tanh_fwd_f32(
    const float *x,
    float alpha,
    const float *weight,
    const float *bias,
    float *out,
    int64_t N,
    int64_t C,
    int num_threads
) {
    if (N <= 0 || C <= 0) {
        return;
    }
    DynamicTanhFwdArgs args = {x, alpha, weight, bias, out, C};
    int nw = choose_workers(N, N * C, num_threads);
    run_parallel(nw, N, dynamic_tanh_fwd_worker, &args);
}

typedef struct {
    const float *x;
    float alpha;
    const float *weight;
    const float *grad_out;
    float *grad_x;         // may be NULL
    double *da_partials;   // [nw], may be NULL
    double *dw_partials;   // [nw * C], may be NULL
    double *db_partials;   // [nw * C], may be NULL
    float *tile_buf;       // [nw * 2 * C], may be NULL
    int64_t C;
} DynamicTanhBwdArgs;

static void dynamic_tanh_bwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)nw;
    const DynamicTanhBwdArgs *a = (const DynamicTanhBwdArgs *)arg;
    const int64_t C = a->C;
    const float alpha = a->alpha;
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 one = _mm256_set1_ps(1.0f);
    const float *w = a->weight;
    const int want_x = a->grad_x != NULL;
    const int want_a = a->da_partials != NULL;
    const int want_w = a->dw_partials != NULL;
    const int want_b = a->db_partials != NULL;

    double da_acc = 0.0;
    double *dw_acc = want_w ? (a->dw_partials + (int64_t)tid * C) : NULL;
    double *db_acc = want_b ? (a->db_partials + (int64_t)tid * C) : NULL;
    float *dw_tile = want_w ? (a->tile_buf + (int64_t)tid * C) : NULL;

    for (int64_t base = n0; base < n1; base += TILE_ROWS) {
        int64_t end = base + TILE_ROWS;
        if (end > n1) {
            end = n1;
        }
        if (want_w) {
            memset(dw_tile, 0, (size_t)C * sizeof(float));
        }
        for (int64_t n = base; n < end; n++) {
            const float *xr = a->x + n * C;
            const float *gor = a->grad_out + n * C;
            float *gxr = want_x ? (a->grad_x + n * C) : NULL;
            __m256 vda0 = _mm256_setzero_ps();
            __m256 vda1 = _mm256_setzero_ps();
            double sda = 0.0;
            int64_t c = 0;

            if (want_x && want_a && want_w && want_b) {
                for (; c + 16 <= C; c += 16) {
                    __m256 x0 = _mm256_loadu_ps(xr + c);
                    __m256 x1 = _mm256_loadu_ps(xr + c + 8);
                    __m256 g0 = _mm256_loadu_ps(gor + c);
                    __m256 g1 = _mm256_loadu_ps(gor + c + 8);
                    __m256 t0 = fast_tanh_avx2(_mm256_mul_ps(valpha, x0));
                    __m256 t1 = fast_tanh_avx2(_mm256_mul_ps(valpha, x1));
                    add_f32_to_f64_avx2(db_acc + c,     g0);
                    add_f32_to_f64_avx2(db_acc + c + 8, g1);
                    _mm256_storeu_ps(dw_tile + c,     _mm256_fmadd_ps(g0, t0, _mm256_loadu_ps(dw_tile + c)));
                    _mm256_storeu_ps(dw_tile + c + 8, _mm256_fmadd_ps(g1, t1, _mm256_loadu_ps(dw_tile + c + 8)));
                    __m256 dz0 = _mm256_mul_ps(_mm256_mul_ps(g0, _mm256_loadu_ps(w + c)),     _mm256_fnmadd_ps(t0, t0, one));
                    __m256 dz1 = _mm256_mul_ps(_mm256_mul_ps(g1, _mm256_loadu_ps(w + c + 8)), _mm256_fnmadd_ps(t1, t1, one));
                    _mm256_storeu_ps(gxr + c,     _mm256_mul_ps(dz0, valpha));
                    _mm256_storeu_ps(gxr + c + 8, _mm256_mul_ps(dz1, valpha));
                    vda0 = _mm256_fmadd_ps(dz0, x0, vda0);
                    vda1 = _mm256_fmadd_ps(dz1, x1, vda1);
                }
                for (; c + 8 <= C; c += 8) {
                    __m256 vx = _mm256_loadu_ps(xr + c);
                    __m256 vgo = _mm256_loadu_ps(gor + c);
                    __m256 vt = fast_tanh_avx2(_mm256_mul_ps(valpha, vx));
                    add_f32_to_f64_avx2(db_acc + c, vgo);
                    _mm256_storeu_ps(dw_tile + c, _mm256_fmadd_ps(vgo, vt, _mm256_loadu_ps(dw_tile + c)));
                    __m256 vdt = _mm256_mul_ps(vgo, _mm256_loadu_ps(w + c));
                    __m256 vdz = _mm256_mul_ps(vdt, _mm256_fnmadd_ps(vt, vt, one));
                    _mm256_storeu_ps(gxr + c, _mm256_mul_ps(vdz, valpha));
                    vda0 = _mm256_fmadd_ps(vdz, vx, vda0);
                }
            } else {
                for (; c + 8 <= C; c += 8) {
                    __m256 vx = _mm256_loadu_ps(xr + c);
                    __m256 vgo = _mm256_loadu_ps(gor + c);
                    if (want_b) {
                        add_f32_to_f64_avx2(db_acc + c, vgo);
                    }
                    if (want_w || want_x || want_a) {
                        __m256 vt = fast_tanh_avx2(_mm256_mul_ps(valpha, vx));
                        if (want_w) {
                            _mm256_storeu_ps(dw_tile + c, _mm256_fmadd_ps(vgo, vt, _mm256_loadu_ps(dw_tile + c)));
                        }
                        if (want_x || want_a) {
                            __m256 vdt = _mm256_mul_ps(vgo, _mm256_loadu_ps(w + c));
                            __m256 vdz = _mm256_mul_ps(vdt, _mm256_fnmadd_ps(vt, vt, one));
                            if (want_x) {
                                _mm256_storeu_ps(gxr + c, _mm256_mul_ps(vdz, valpha));
                            }
                            if (want_a) {
                                vda0 = _mm256_fmadd_ps(vdz, vx, vda0);
                            }
                        }
                    }
                }
            }

            for (; c < C; c++) {
                float fx = xr[c];
                float fgo = gor[c];
                if (want_b) {
                    db_acc[c] += (double)fgo;
                }
                if (want_w || want_x || want_a) {
                    float ft = tanhf(alpha * fx);
                    if (want_w) {
                        dw_tile[c] += fgo * ft;
                    }
                    if (want_x || want_a) {
                        float fdz = (fgo * w[c]) * (1.0f - ft * ft);
                        if (want_x) {
                            gxr[c] = fdz * alpha;
                        }
                        if (want_a) {
                            sda += (double)fdz * (double)fx;
                        }
                    }
                }
            }
            if (want_a) {
                da_acc += hsum256_to_double(vda0) + hsum256_to_double(vda1) + sda;
            }
        }
        if (want_w) {
            flush_f32_to_f64(dw_acc, dw_tile, C);
        }
    }
    if (want_a) {
        a->da_partials[tid] = da_acc;
    }
}

int dynamic_tanh_bwd_f32(
    const float *x,
    float alpha,
    const float *weight,
    const float *grad_out,
    float *grad_x,
    float *grad_alpha,
    float *grad_weight,
    float *grad_bias,
    int64_t N,
    int64_t C,
    int num_threads
) {
    if (C <= 0) {
        if (grad_alpha) {
            *grad_alpha = 0.0f;
        }
        return OPS_OK;
    }
    if (N <= 0) {
        if (grad_alpha) {
            *grad_alpha = 0.0f;
        }
        if (grad_weight) {
            memset(grad_weight, 0, (size_t)C * sizeof(float));
        }
        if (grad_bias) {
            memset(grad_bias, 0, (size_t)C * sizeof(float));
        }
        return OPS_OK;
    }
    if (!grad_x && !grad_alpha && !grad_weight && !grad_bias) {
        return OPS_OK;
    }

    int nw = choose_workers(N, N * C, num_threads);
    double da_stack[MAX_WORKERS] = {0};
    double dw_stack[4096];
    double db_stack[4096];
    float tile_stack[8192];

    double *da_partials = grad_alpha ? da_stack : NULL;
    double *dw_partials = NULL;
    double *db_partials = NULL;
    float *tile_buf = NULL;
    int64_t nwC = (int64_t)nw * C;

    if (grad_weight) {
        if (nwC <= 4096) {
            dw_partials = dw_stack;
            memset(dw_partials, 0, (size_t)nwC * sizeof(double));
        } else {
            dw_partials = (double *)calloc((size_t)nwC, sizeof(double));
            if (!dw_partials) {
                return OPS_ERR_NOMEM;
            }
        }
    }
    if (grad_bias) {
        if (nwC <= 4096) {
            db_partials = db_stack;
            memset(db_partials, 0, (size_t)nwC * sizeof(double));
        } else {
            db_partials = (double *)calloc((size_t)nwC, sizeof(double));
            if (!db_partials) {
                if (dw_partials && dw_partials != dw_stack) {
                    free(dw_partials);
                }
                return OPS_ERR_NOMEM;
            }
        }
    }
    if (grad_weight) {
        if (nwC <= 8192) {
            tile_buf = tile_stack;
        } else {
            tile_buf = (float *)malloc((size_t)nwC * sizeof(float));
            if (!tile_buf) {
                if (dw_partials && dw_partials != dw_stack) {
                    free(dw_partials);
                }
                if (db_partials && db_partials != db_stack) {
                    free(db_partials);
                }
                return OPS_ERR_NOMEM;
            }
        }
    }

    DynamicTanhBwdArgs args = {
        x, alpha, weight, grad_out, grad_x,
        da_partials, dw_partials, db_partials, tile_buf, C
    };
    run_parallel(nw, N, dynamic_tanh_bwd_worker, &args);

    if (grad_alpha) {
        double total = 0.0;
        for (int t = 0; t < nw; t++) {
            total += da_partials[t];
        }
        *grad_alpha = (float)total;
    }
    if (grad_weight) {
        for (int64_t c = 0; c < C; c++) {
            double s = 0.0;
            for (int t = 0; t < nw; t++) {
                s += dw_partials[(int64_t)t * C + c];
            }
            grad_weight[c] = (float)s;
        }
    }
    if (grad_bias) {
        for (int64_t c = 0; c < C; c++) {
            double s = 0.0;
            for (int t = 0; t < nw; t++) {
                s += db_partials[(int64_t)t * C + c];
            }
            grad_bias[c] = (float)s;
        }
    }

    if (tile_buf && tile_buf != tile_stack) {
        free(tile_buf);
    }
    if (dw_partials && dw_partials != dw_stack) {
        free(dw_partials);
    }
    if (db_partials && db_partials != db_stack) {
        free(db_partials);
    }
    return OPS_OK;
}

// ============================================================================
// 3. local_mix: out[t] = w0*x[t] + w1*x[t-1] + w2*x[t-2]
// ============================================================================

typedef struct {
    const float *x;
    const float *w0;
    const float *w1;
    const float *w2;
    float *out;
    int64_t T;
    int64_t C;
} LocalMixFwdArgs;

static void local_mix_fwd_worker(int tid, int nw, int64_t b0, int64_t b1, void *arg) {
    (void)tid;
    (void)nw;
    const LocalMixFwdArgs *a = (const LocalMixFwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t C = a->C;
    const int64_t row_stride = T * C;
    const float *w0 = a->w0;
    const float *w1 = a->w1;
    const float *w2 = a->w2;

    for (int64_t b = b0; b < b1; b++) {
        const float *xb = a->x + b * row_stride;
        float *ob = a->out + b * row_stride;

        // t = 0
        {
            int64_t c = 0;
            for (; c + 8 <= C; c += 8) {
                _mm256_storeu_ps(ob + c, _mm256_mul_ps(_mm256_loadu_ps(xb + c), _mm256_loadu_ps(w0 + c)));
            }
            for (; c < C; c++) {
                ob[c] = xb[c] * w0[c];
            }
        }
        // t = 1
        if (T >= 2) {
            const float *x0 = xb + C;
            const float *x1 = xb;
            float *ot = ob + C;
            int64_t c = 0;
            for (; c + 8 <= C; c += 8) {
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(x0 + c), _mm256_loadu_ps(w0 + c));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c), _mm256_loadu_ps(w1 + c), acc);
                _mm256_storeu_ps(ot + c, acc);
            }
            for (; c < C; c++) {
                ot[c] = x0[c] * w0[c] + x1[c] * w1[c];
            }
        }
        // t >= 2
        for (int64_t t = 2; t < T; t++) {
            const float *x0 = xb + t * C;
            const float *x1 = xb + (t - 1) * C;
            const float *x2 = xb + (t - 2) * C;
            float *ot = ob + t * C;
            int64_t c = 0;
            for (; c + 16 <= C; c += 16) {
                __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(x0 + c),     _mm256_loadu_ps(w0 + c));
                __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(x0 + c + 8), _mm256_loadu_ps(w0 + c + 8));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c),     _mm256_loadu_ps(w1 + c),     a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c + 8), _mm256_loadu_ps(w1 + c + 8), a1);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c),     _mm256_loadu_ps(w2 + c),     a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c + 8), _mm256_loadu_ps(w2 + c + 8), a1);
                _mm256_storeu_ps(ot + c,     a0);
                _mm256_storeu_ps(ot + c + 8, a1);
            }
            for (; c + 8 <= C; c += 8) {
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(x0 + c), _mm256_loadu_ps(w0 + c));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c), _mm256_loadu_ps(w1 + c), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c), _mm256_loadu_ps(w2 + c), acc);
                _mm256_storeu_ps(ot + c, acc);
            }
            for (; c < C; c++) {
                ot[c] = x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c];
            }
        }
    }
}

void local_mix_fwd_f32(
    const float *x,
    const float *w0,
    const float *w1,
    const float *w2,
    float *out,
    int64_t B,
    int64_t T,
    int64_t C,
    int num_threads
) {
    if (B <= 0 || T <= 0 || C <= 0) {
        return;
    }
    LocalMixFwdArgs args = {x, w0, w1, w2, out, T, C};
    int nw = choose_workers(B, B * T * C, num_threads);
    run_parallel(nw, B, local_mix_fwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *w0;
    const float *w1;
    const float *w2;
    const float *grad_out;
    float *grad_x;
    double *dw_partials;  // [nw * 3 * C], may be NULL
    float *tile_buf;      // [nw * 3 * C], may be NULL
    int64_t T;
    int64_t C;
} LocalMixBwdArgs;

static void local_mix_bwd_worker(int tid, int nw, int64_t b0, int64_t b1, void *arg) {
    (void)nw;
    const LocalMixBwdArgs *a = (const LocalMixBwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t C = a->C;
    const int64_t row_stride = T * C;
    const float *w0 = a->w0;
    const float *w1 = a->w1;
    const float *w2 = a->w2;
    const int want_x = a->grad_x != NULL;
    const int want_w = a->dw_partials != NULL;

    double *dw0_acc = want_w ? (a->dw_partials + (int64_t)tid * 3 * C) : NULL;
    double *dw1_acc = want_w ? (dw0_acc + C) : NULL;
    double *dw2_acc = want_w ? (dw1_acc + C) : NULL;
    float *dw0_tile = want_w ? (a->tile_buf + (int64_t)tid * 3 * C) : NULL;
    float *dw1_tile = want_w ? (dw0_tile + C) : NULL;
    float *dw2_tile = want_w ? (dw1_tile + C) : NULL;

    for (int64_t b = b0; b < b1; b++) {
        const float *xb = a->x + b * row_stride;
        const float *gob = a->grad_out + b * row_stride;
        float *gxb = want_x ? (a->grad_x + b * row_stride) : NULL;

        for (int64_t base = 0; base < T; base += TILE_ROWS) {
            int64_t end = base + TILE_ROWS;
            if (end > T) {
                end = T;
            }
            if (want_w) {
                memset(dw0_tile, 0, (size_t)(3 * C) * sizeof(float));
            }
            for (int64_t t = base; t < end; t++) {
                const float *go0 = gob + t * C;
                const float *go1 = (t + 1 < T) ? (gob + (t + 1) * C) : NULL;
                const float *go2 = (t + 2 < T) ? (gob + (t + 2) * C) : NULL;
                const float *x0 = xb + t * C;
                const float *x1 = (t >= 1) ? (xb + (t - 1) * C) : NULL;
                const float *x2 = (t >= 2) ? (xb + (t - 2) * C) : NULL;
                float *gxt = want_x ? (gxb + t * C) : NULL;

                int64_t c = 0;
                if (want_x && want_w && go2 && x2) {
                    // Interior timesteps: 2 <= t <= T - 3 (almost all of T=1024).
                    for (; c + 16 <= C; c += 16) {
                        __m256 g0 = _mm256_loadu_ps(go0 + c);
                        __m256 g1 = _mm256_loadu_ps(go0 + c + 8);
                        __m256 gx0 = _mm256_mul_ps(g0, _mm256_loadu_ps(w0 + c));
                        __m256 gx1 = _mm256_mul_ps(g1, _mm256_loadu_ps(w0 + c + 8));
                        gx0 = _mm256_fmadd_ps(_mm256_loadu_ps(go1 + c),     _mm256_loadu_ps(w1 + c),     gx0);
                        gx1 = _mm256_fmadd_ps(_mm256_loadu_ps(go1 + c + 8), _mm256_loadu_ps(w1 + c + 8), gx1);
                        gx0 = _mm256_fmadd_ps(_mm256_loadu_ps(go2 + c),     _mm256_loadu_ps(w2 + c),     gx0);
                        gx1 = _mm256_fmadd_ps(_mm256_loadu_ps(go2 + c + 8), _mm256_loadu_ps(w2 + c + 8), gx1);
                        _mm256_storeu_ps(gxt + c,     gx0);
                        _mm256_storeu_ps(gxt + c + 8, gx1);

                        _mm256_storeu_ps(dw0_tile + c,     _mm256_fmadd_ps(_mm256_loadu_ps(x0 + c),     g0, _mm256_loadu_ps(dw0_tile + c)));
                        _mm256_storeu_ps(dw0_tile + c + 8, _mm256_fmadd_ps(_mm256_loadu_ps(x0 + c + 8), g1, _mm256_loadu_ps(dw0_tile + c + 8)));
                        _mm256_storeu_ps(dw1_tile + c,     _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c),     g0, _mm256_loadu_ps(dw1_tile + c)));
                        _mm256_storeu_ps(dw1_tile + c + 8, _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c + 8), g1, _mm256_loadu_ps(dw1_tile + c + 8)));
                        _mm256_storeu_ps(dw2_tile + c,     _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c),     g0, _mm256_loadu_ps(dw2_tile + c)));
                        _mm256_storeu_ps(dw2_tile + c + 8, _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c + 8), g1, _mm256_loadu_ps(dw2_tile + c + 8)));
                    }
                    for (; c + 8 <= C; c += 8) {
                        __m256 vg0 = _mm256_loadu_ps(go0 + c);
                        __m256 gx = _mm256_mul_ps(vg0, _mm256_loadu_ps(w0 + c));
                        gx = _mm256_fmadd_ps(_mm256_loadu_ps(go1 + c), _mm256_loadu_ps(w1 + c), gx);
                        gx = _mm256_fmadd_ps(_mm256_loadu_ps(go2 + c), _mm256_loadu_ps(w2 + c), gx);
                        _mm256_storeu_ps(gxt + c, gx);

                        _mm256_storeu_ps(dw0_tile + c, _mm256_fmadd_ps(_mm256_loadu_ps(x0 + c), vg0, _mm256_loadu_ps(dw0_tile + c)));
                        _mm256_storeu_ps(dw1_tile + c, _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c), vg0, _mm256_loadu_ps(dw1_tile + c)));
                        _mm256_storeu_ps(dw2_tile + c, _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c), vg0, _mm256_loadu_ps(dw2_tile + c)));
                    }
                } else {
                    for (; c + 8 <= C; c += 8) {
                        __m256 vg0 = _mm256_loadu_ps(go0 + c);
                        if (want_x) {
                            __m256 gx = _mm256_mul_ps(vg0, _mm256_loadu_ps(w0 + c));
                            if (go1) {
                                gx = _mm256_fmadd_ps(_mm256_loadu_ps(go1 + c), _mm256_loadu_ps(w1 + c), gx);
                            }
                            if (go2) {
                                gx = _mm256_fmadd_ps(_mm256_loadu_ps(go2 + c), _mm256_loadu_ps(w2 + c), gx);
                            }
                            _mm256_storeu_ps(gxt + c, gx);
                        }
                        if (want_w) {
                            _mm256_storeu_ps(dw0_tile + c, _mm256_fmadd_ps(_mm256_loadu_ps(x0 + c), vg0, _mm256_loadu_ps(dw0_tile + c)));
                            if (x1) {
                                _mm256_storeu_ps(dw1_tile + c, _mm256_fmadd_ps(_mm256_loadu_ps(x1 + c), vg0, _mm256_loadu_ps(dw1_tile + c)));
                            }
                            if (x2) {
                                _mm256_storeu_ps(dw2_tile + c, _mm256_fmadd_ps(_mm256_loadu_ps(x2 + c), vg0, _mm256_loadu_ps(dw2_tile + c)));
                            }
                        }
                    }
                }
                for (; c < C; c++) {
                    float fg0 = go0[c];
                    if (want_x) {
                        float fgx = fg0 * w0[c];
                        if (go1) {
                            fgx += go1[c] * w1[c];
                        }
                        if (go2) {
                            fgx += go2[c] * w2[c];
                        }
                        gxt[c] = fgx;
                    }
                    if (want_w) {
                        dw0_tile[c] += x0[c] * fg0;
                        if (x1) {
                            dw1_tile[c] += x1[c] * fg0;
                        }
                        if (x2) {
                            dw2_tile[c] += x2[c] * fg0;
                        }
                    }
                }
            }
            if (want_w) {
                flush_f32_to_f64(dw0_acc, dw0_tile, C);
                flush_f32_to_f64(dw1_acc, dw1_tile, C);
                flush_f32_to_f64(dw2_acc, dw2_tile, C);
            }
        }
    }
}

int local_mix_bwd_f32(
    const float *x,
    const float *w0,
    const float *w1,
    const float *w2,
    const float *grad_out,
    float *grad_x,
    float *grad_weights,
    int64_t B,
    int64_t T,
    int64_t C,
    int num_threads
) {
    if (C <= 0) {
        return OPS_OK;
    }
    if (B <= 0 || T <= 0) {
        if (grad_weights) {
            memset(grad_weights, 0, (size_t)(3 * C) * sizeof(float));
        }
        return OPS_OK;
    }
    if (!grad_x && !grad_weights) {
        return OPS_OK;
    }

    int nw = choose_workers(B, B * T * C, num_threads);
    double dw_stack[6144];
    float tile_stack[6144];
    double *dw_partials = NULL;
    float *tile_buf = NULL;
    int64_t nw3C = (int64_t)nw * 3 * C;

    if (grad_weights) {
        if (nw3C <= 6144) {
            dw_partials = dw_stack;
            memset(dw_partials, 0, (size_t)nw3C * sizeof(double));
            tile_buf = tile_stack;
        } else {
            dw_partials = (double *)calloc((size_t)nw3C, sizeof(double));
            tile_buf = (float *)malloc((size_t)nw3C * sizeof(float));
            if (!dw_partials || !tile_buf) {
                free(dw_partials);
                free(tile_buf);
                return OPS_ERR_NOMEM;
            }
        }
    }

    LocalMixBwdArgs args = {x, w0, w1, w2, grad_out, grad_x, dw_partials, tile_buf, T, C};
    run_parallel(nw, B, local_mix_bwd_worker, &args);

    if (grad_weights) {
        for (int lag = 0; lag < 3; lag++) {
            float *dst = grad_weights + (int64_t)lag * C;
            for (int64_t c = 0; c < C; c++) {
                double s = 0.0;
                for (int t = 0; t < nw; t++) {
                    s += dw_partials[((int64_t)t * 3 + lag) * C + c];
                }
                dst[c] = (float)s;
            }
        }
    }

    if (dw_partials && dw_partials != dw_stack) {
        free(dw_partials);
        free(tile_buf);
    }
    return OPS_OK;
}

// ============================================================================
// 4. mix_previous: out[t] = x[t] + share * (x[t - 1] - x[t]), with x[-1] = 0
// ============================================================================

typedef struct {
    const float *x;
    const float *share;
    float *out;
    int64_t T;
    int64_t C;
} MixPrevFwdArgs;

static void mix_previous_fwd_worker(int tid, int nw, int64_t b0, int64_t b1, void *arg) {
    (void)tid;
    (void)nw;
    const MixPrevFwdArgs *a = (const MixPrevFwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t C = a->C;
    const int64_t row_stride = T * C;
    const float *s = a->share;
    const __m256 one = _mm256_set1_ps(1.0f);

    for (int64_t b = b0; b < b1; b++) {
        const float *xb = a->x + b * row_stride;
        float *ob = a->out + b * row_stride;

        // t = 0: out[0] = (1 - s) * x[0]
        {
            int64_t c = 0;
            for (; c + 8 <= C; c += 8) {
                __m256 vs = _mm256_loadu_ps(s + c);
                __m256 vx = _mm256_loadu_ps(xb + c);
                _mm256_storeu_ps(ob + c, _mm256_mul_ps(_mm256_sub_ps(one, vs), vx));
            }
            for (; c < C; c++) {
                ob[c] = (1.0f - s[c]) * xb[c];
            }
        }
        // t >= 1: match torch.lerp weight-branch formula to avoid cancellation when |s| >= 0.5
        for (int64_t t = 1; t < T; t++) {
            const float *xt = xb + t * C;
            const float *xp = xb + (t - 1) * C;
            float *ot = ob + t * C;
            int64_t c = 0;
            for (; c + 16 <= C; c += 16) {
                __m256 x0 = _mm256_loadu_ps(xt + c);
                __m256 x1 = _mm256_loadu_ps(xt + c + 8);
                __m256 p0 = _mm256_loadu_ps(xp + c);
                __m256 p1 = _mm256_loadu_ps(xp + c + 8);
                __m256 s0 = _mm256_loadu_ps(s + c);
                __m256 s1 = _mm256_loadu_ps(s + c + 8);
                _mm256_storeu_ps(ot + c,     lerp_avx2(x0, p0, s0));
                _mm256_storeu_ps(ot + c + 8, lerp_avx2(x1, p1, s1));
            }
            for (; c + 8 <= C; c += 8) {
                __m256 vx = _mm256_loadu_ps(xt + c);
                __m256 vp = _mm256_loadu_ps(xp + c);
                __m256 vs = _mm256_loadu_ps(s + c);
                _mm256_storeu_ps(ot + c, lerp_avx2(vx, vp, vs));
            }
            for (; c < C; c++) {
                ot[c] = lerp_scalar(xt[c], xp[c], s[c]);
            }
        }
    }
}

void mix_previous_fwd_f32(
    const float *x,
    const float *share,
    float *out,
    int64_t B,
    int64_t T,
    int64_t C,
    int num_threads
) {
    if (B <= 0 || T <= 0 || C <= 0) {
        return;
    }
    MixPrevFwdArgs args = {x, share, out, T, C};
    int nw = choose_workers(B, B * T * C, num_threads);
    run_parallel(nw, B, mix_previous_fwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *share;
    const float *grad_out;
    float *grad_x;
    double *ds_partials;  // [nw * C], may be NULL
    float *tile_buf;      // [nw * C], may be NULL
    int64_t T;
    int64_t C;
} MixPrevBwdArgs;

static void mix_previous_bwd_worker(int tid, int nw, int64_t b0, int64_t b1, void *arg) {
    (void)nw;
    const MixPrevBwdArgs *a = (const MixPrevBwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t C = a->C;
    const int64_t row_stride = T * C;
    const float *s = a->share;
    const __m256 one = _mm256_set1_ps(1.0f);
    const int want_x = a->grad_x != NULL;
    const int want_s = a->ds_partials != NULL;

    double *ds_acc = want_s ? (a->ds_partials + (int64_t)tid * C) : NULL;
    float *ds_tile = want_s ? (a->tile_buf + (int64_t)tid * C) : NULL;

    for (int64_t b = b0; b < b1; b++) {
        const float *xb = a->x + b * row_stride;
        const float *gob = a->grad_out + b * row_stride;
        float *gxb = want_x ? (a->grad_x + b * row_stride) : NULL;

        for (int64_t base = 0; base < T; base += TILE_ROWS) {
            int64_t end = base + TILE_ROWS;
            if (end > T) {
                end = T;
            }
            if (want_s) {
                memset(ds_tile, 0, (size_t)C * sizeof(float));
            }
            for (int64_t t = base; t < end; t++) {
                const float *xt = xb + t * C;
                const float *xp = (t >= 1) ? (xb + (t - 1) * C) : NULL;
                const float *got = gob + t * C;
                const float *gon = (t + 1 < T) ? (gob + (t + 1) * C) : NULL;
                float *gxt = want_x ? (gxb + t * C) : NULL;

                int64_t c = 0;
                if (want_x && want_s && xp && gon) {
                    // Interior timesteps: 1 <= t <= T - 2.
                    for (; c + 16 <= C; c += 16) {
                        __m256 g0 = _mm256_loadu_ps(got + c);
                        __m256 g1 = _mm256_loadu_ps(got + c + 8);
                        __m256 n0 = _mm256_loadu_ps(gon + c);
                        __m256 n1 = _mm256_loadu_ps(gon + c + 8);
                        __m256 s0 = _mm256_loadu_ps(s + c);
                        __m256 s1 = _mm256_loadu_ps(s + c + 8);
                        _mm256_storeu_ps(gxt + c,     _mm256_fmadd_ps(s0, n0, _mm256_mul_ps(_mm256_sub_ps(one, s0), g0)));
                        _mm256_storeu_ps(gxt + c + 8, _mm256_fmadd_ps(s1, n1, _mm256_mul_ps(_mm256_sub_ps(one, s1), g1)));

                        __m256 dx0 = _mm256_sub_ps(_mm256_loadu_ps(xp + c),     _mm256_loadu_ps(xt + c));
                        __m256 dx1 = _mm256_sub_ps(_mm256_loadu_ps(xp + c + 8), _mm256_loadu_ps(xt + c + 8));
                        _mm256_storeu_ps(ds_tile + c,     _mm256_fmadd_ps(dx0, g0, _mm256_loadu_ps(ds_tile + c)));
                        _mm256_storeu_ps(ds_tile + c + 8, _mm256_fmadd_ps(dx1, g1, _mm256_loadu_ps(ds_tile + c + 8)));
                    }
                    for (; c + 8 <= C; c += 8) {
                        __m256 vg = _mm256_loadu_ps(got + c);
                        __m256 vn = _mm256_loadu_ps(gon + c);
                        __m256 vs = _mm256_loadu_ps(s + c);
                        _mm256_storeu_ps(gxt + c, _mm256_fmadd_ps(vs, vn, _mm256_mul_ps(_mm256_sub_ps(one, vs), vg)));
                        __m256 vdx = _mm256_sub_ps(_mm256_loadu_ps(xp + c), _mm256_loadu_ps(xt + c));
                        _mm256_storeu_ps(ds_tile + c, _mm256_fmadd_ps(vdx, vg, _mm256_loadu_ps(ds_tile + c)));
                    }
                } else {
                    for (; c + 8 <= C; c += 8) {
                        __m256 vg = _mm256_loadu_ps(got + c);
                        if (want_x) {
                            __m256 vs = _mm256_loadu_ps(s + c);
                            if (gon) {
                                __m256 vn = _mm256_loadu_ps(gon + c);
                                _mm256_storeu_ps(gxt + c, _mm256_fmadd_ps(vs, vn, _mm256_mul_ps(_mm256_sub_ps(one, vs), vg)));
                            } else {
                                _mm256_storeu_ps(gxt + c, _mm256_mul_ps(_mm256_sub_ps(one, vs), vg));
                            }
                        }
                        if (want_s) {
                            __m256 vxt = _mm256_loadu_ps(xt + c);
                            __m256 vxp = xp ? _mm256_loadu_ps(xp + c) : _mm256_setzero_ps();
                            __m256 vdx = _mm256_sub_ps(vxp, vxt);
                            _mm256_storeu_ps(ds_tile + c, _mm256_fmadd_ps(vdx, vg, _mm256_loadu_ps(ds_tile + c)));
                        }
                    }
                }
                for (; c < C; c++) {
                    float fg = got[c];
                    if (want_x) {
                        gxt[c] = gon ? ((1.0f - s[c]) * fg + s[c] * gon[c]) : ((1.0f - s[c]) * fg);
                    }
                    if (want_s) {
                        float prev = xp ? xp[c] : 0.0f;
                        ds_tile[c] += (prev - xt[c]) * fg;
                    }
                }
            }
            if (want_s) {
                flush_f32_to_f64(ds_acc, ds_tile, C);
            }
        }
    }
}

int mix_previous_bwd_f32(
    const float *x,
    const float *share,
    const float *grad_out,
    float *grad_x,
    float *grad_share,
    int64_t B,
    int64_t T,
    int64_t C,
    int num_threads
) {
    if (C <= 0) {
        return OPS_OK;
    }
    if (B <= 0 || T <= 0) {
        if (grad_share) {
            memset(grad_share, 0, (size_t)C * sizeof(float));
        }
        return OPS_OK;
    }
    if (!grad_x && !grad_share) {
        return OPS_OK;
    }

    int nw = choose_workers(B, B * T * C, num_threads);
    double ds_stack[4096];
    float tile_stack[4096];
    double *ds_partials = NULL;
    float *tile_buf = NULL;
    int64_t nwC = (int64_t)nw * C;

    if (grad_share) {
        if (nwC <= 4096) {
            ds_partials = ds_stack;
            memset(ds_partials, 0, (size_t)nwC * sizeof(double));
            tile_buf = tile_stack;
        } else {
            ds_partials = (double *)calloc((size_t)nwC, sizeof(double));
            tile_buf = (float *)malloc((size_t)nwC * sizeof(float));
            if (!ds_partials || !tile_buf) {
                free(ds_partials);
                free(tile_buf);
                return OPS_ERR_NOMEM;
            }
        }
    }

    MixPrevBwdArgs args = {x, share, grad_out, grad_x, ds_partials, tile_buf, T, C};
    run_parallel(nw, B, mix_previous_bwd_worker, &args);

    if (grad_share) {
        for (int64_t c = 0; c < C; c++) {
            double total = 0.0;
            for (int t = 0; t < nw; t++) {
                total += ds_partials[(int64_t)t * C + c];
            }
            grad_share[c] = (float)total;
        }
    }

    if (ds_partials && ds_partials != ds_stack) {
        free(ds_partials);
        free(tile_buf);
    }
    return OPS_OK;
}

// ============================================================================
// 5. scalar_prelu: out[i] = x[i] > 0 ? x[i] : slope * x[i]
// ============================================================================

typedef struct {
    const float *x;
    float slope;
    float *out;
} ScalarPreluFwdArgs;

static void scalar_prelu_fwd_worker(int tid, int nw, int64_t i0, int64_t i1, void *arg) {
    (void)tid;
    (void)nw;
    const ScalarPreluFwdArgs *a = (const ScalarPreluFwdArgs *)arg;
    const float *x = a->x;
    float *out = a->out;
    const float slope = a->slope;
    const __m256 vs = _mm256_set1_ps(slope);
    const __m256 zero = _mm256_setzero_ps();

    int64_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + i + 8);
        __m256 m0 = _mm256_cmp_ps(x0, zero, _CMP_GT_OQ);
        __m256 m1 = _mm256_cmp_ps(x1, zero, _CMP_GT_OQ);
        _mm256_storeu_ps(out + i,     _mm256_blendv_ps(_mm256_mul_ps(x0, vs), x0, m0));
        _mm256_storeu_ps(out + i + 8, _mm256_blendv_ps(_mm256_mul_ps(x1, vs), x1, m1));
    }
    for (; i + 8 <= i1; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 mask = _mm256_cmp_ps(vx, zero, _CMP_GT_OQ);
        _mm256_storeu_ps(out + i, _mm256_blendv_ps(_mm256_mul_ps(vx, vs), vx, mask));
    }
    for (; i < i1; i++) {
        float fx = x[i];
        out[i] = (fx > 0.0f) ? fx : (slope * fx);
    }
}

void scalar_prelu_fwd_f32(
    const float *x,
    float slope,
    float *out,
    int64_t N,
    int num_threads
) {
    if (N <= 0) {
        return;
    }
    ScalarPreluFwdArgs args = {x, slope, out};
    int nw = choose_workers(N / 1024 + 1, N, num_threads);
    run_parallel(nw, N, scalar_prelu_fwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *grad_out;
    float slope;
    float *grad_x;
    double *ds_partials;
} ScalarPreluBwdArgs;

static void scalar_prelu_bwd_worker(int tid, int nw, int64_t i0, int64_t i1, void *arg) {
    (void)nw;
    const ScalarPreluBwdArgs *a = (const ScalarPreluBwdArgs *)arg;
    const float *x = a->x;
    const float *go = a->grad_out;
    float *gx = a->grad_x;
    const float slope = a->slope;
    const __m256 vs = _mm256_set1_ps(slope);
    const __m256 zero = _mm256_setzero_ps();
    const int want_x = gx != NULL;
    const int want_s = a->ds_partials != NULL;

    double ds_acc = 0.0;
    const int64_t chunk = 2048;
    for (int64_t base = i0; base < i1; base += chunk) {
        int64_t end = base + chunk;
        if (end > i1) {
            end = i1;
        }
        __m256 vds0 = _mm256_setzero_ps();
        __m256 vds1 = _mm256_setzero_ps();
        double sds = 0.0;
        int64_t i = base;
        if (want_x && want_s) {
            for (; i + 16 <= end; i += 16) {
                __m256 x0 = _mm256_loadu_ps(x + i);
                __m256 x1 = _mm256_loadu_ps(x + i + 8);
                __m256 g0 = _mm256_loadu_ps(go + i);
                __m256 g1 = _mm256_loadu_ps(go + i + 8);
                __m256 m0 = _mm256_cmp_ps(x0, zero, _CMP_GT_OQ);
                __m256 m1 = _mm256_cmp_ps(x1, zero, _CMP_GT_OQ);
                _mm256_storeu_ps(gx + i,     _mm256_blendv_ps(_mm256_mul_ps(g0, vs), g0, m0));
                _mm256_storeu_ps(gx + i + 8, _mm256_blendv_ps(_mm256_mul_ps(g1, vs), g1, m1));
                vds0 = _mm256_add_ps(vds0, _mm256_andnot_ps(m0, _mm256_mul_ps(x0, g0)));
                vds1 = _mm256_add_ps(vds1, _mm256_andnot_ps(m1, _mm256_mul_ps(x1, g1)));
            }
        }
        for (; i + 8 <= end; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vg = _mm256_loadu_ps(go + i);
            __m256 mask = _mm256_cmp_ps(vx, zero, _CMP_GT_OQ);
            if (want_x) {
                _mm256_storeu_ps(gx + i, _mm256_blendv_ps(_mm256_mul_ps(vg, vs), vg, mask));
            }
            if (want_s) {
                vds0 = _mm256_add_ps(vds0, _mm256_andnot_ps(mask, _mm256_mul_ps(vx, vg)));
            }
        }
        for (; i < end; i++) {
            float fx = x[i];
            float fg = go[i];
            if (fx > 0.0f) {
                if (want_x) {
                    gx[i] = fg;
                }
            } else {
                if (want_x) {
                    gx[i] = slope * fg;
                }
                if (want_s) {
                    sds += (double)fx * (double)fg;
                }
            }
        }
        if (want_s) {
            ds_acc += hsum256_to_double(vds0) + hsum256_to_double(vds1) + sds;
        }
    }
    if (want_s) {
        a->ds_partials[tid] = ds_acc;
    }
}

void scalar_prelu_bwd_f32(
    const float *x,
    const float *grad_out,
    float slope,
    float *grad_x,
    float *grad_slope,
    int64_t N,
    int num_threads
) {
    if (N <= 0) {
        if (grad_slope) {
            *grad_slope = 0.0f;
        }
        return;
    }
    if (!grad_x && !grad_slope) {
        return;
    }
    int nw = choose_workers(N / 1024 + 1, N, num_threads);
    double ds_stack[MAX_WORKERS] = {0};
    ScalarPreluBwdArgs args = {x, grad_out, slope, grad_x, grad_slope ? ds_stack : NULL};
    run_parallel(nw, N, scalar_prelu_bwd_worker, &args);
    if (grad_slope) {
        double total = 0.0;
        for (int t = 0; t < nw; t++) {
            total += ds_stack[t];
        }
        *grad_slope = (float)total;
    }
}

typedef struct {
    float *scores;
    const int64_t *min_key;
    int64_t H;
    int64_t T;
    int64_t bq;
    int64_t L;
    int64_t q0;
    int64_t k_min;
    int64_t window;
    float scale;
} AttnSoftmaxFwdArgs;

static void attn_softmax_fwd_worker(int tid, int nw, int64_t r0, int64_t r1, void *arg) {
    (void)tid;
    (void)nw;
    const AttnSoftmaxFwdArgs *a = (const AttnSoftmaxFwdArgs *)arg;
    const int64_t *min_key = a->min_key;
    const int64_t H = a->H;
    const int64_t T = a->T;
    const int64_t bq = a->bq;
    const int64_t L = a->L;
    const int64_t q0 = a->q0;
    const int64_t k_min = a->k_min;
    const int64_t window = a->window;
    const float scale = a->scale;
    const __m256 vscale = _mm256_set1_ps(scale);

    for (int64_t idx = r0; idx < r1; idx++) {
        int64_t r = idx % bq;
        int64_t qi = q0 + r;
        int64_t left = qi - window;
        if (min_key != NULL) {
            int64_t b = (idx / bq) / H;
            int64_t mk = min_key[b * T + qi];
            if (mk > left) {
                left = mk;
            }
        }
        int64_t c_lo = left - k_min;
        if (c_lo < 0) {
            c_lo = 0;
        }
        int64_t c_hi = qi - k_min + 1;
        if (c_hi > L) {
            c_hi = L;
        }
        float *row = a->scores + idx * L;
        if (c_lo >= c_hi) {
            memset(row, 0, (size_t)L * sizeof(float));
            continue;
        }
        if (c_lo > 0) {
            memset(row, 0, (size_t)c_lo * sizeof(float));
        }
        if (c_hi < L) {
            memset(row + c_hi, 0, (size_t)(L - c_hi) * sizeof(float));
        }

        int64_t c = c_lo;
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        for (; c + 8 <= c_hi; c += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + c));
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vmax);
        float max_raw = -INFINITY;
        for (int k = 0; k < 8; k++) {
            if (isnan(tmp[k]) || tmp[k] > max_raw) {
                max_raw = tmp[k];
            }
        }
        for (; c < c_hi; c++) {
            float v = row[c];
            if (isnan(v) || v > max_raw) {
                max_raw = v;
            }
        }
        if (isinf(max_raw) && max_raw < 0.0f) {
            memset(row + c_lo, 0, (size_t)(c_hi - c_lo) * sizeof(float));
            continue;
        }
        __m256 vmax_raw = _mm256_set1_ps(max_raw);

        __m256d s_lo = _mm256_setzero_pd();
        __m256d s_hi = _mm256_setzero_pd();
        double s_tail = 0.0;
        c = c_lo;
        for (; c + 8 <= c_hi; c += 8) {
            __m256 e = fast_exp_avx2(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + c), vmax_raw), vscale));
            _mm256_storeu_ps(row + c, e);
            s_lo = _mm256_add_pd(s_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            s_hi = _mm256_add_pd(s_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        }
        for (; c < c_hi; c++) {
            float e = expf((row[c] - max_raw) * scale);
            row[c] = e;
            s_tail += (double)e;
        }
        double total = hsum256d(s_lo) + hsum256d(s_hi) + s_tail;
        float inv_sum = (float)(1.0 / total);
        __m256 vinv = _mm256_set1_ps(inv_sum);

        c = c_lo;
        for (; c + 8 <= c_hi; c += 8) {
            _mm256_storeu_ps(row + c, _mm256_mul_ps(_mm256_loadu_ps(row + c), vinv));
        }
        for (; c < c_hi; c++) {
            row[c] *= inv_sum;
        }
    }
}

void attn_masked_softmax_doc_inplace_f32(
    float *scores,
    const int64_t *min_key,
    int64_t B,
    int64_t H,
    int64_t T,
    int64_t bq,
    int64_t L,
    int64_t q0,
    int64_t k_min,
    int64_t window,
    float scale,
    int num_threads
) {
    if (B <= 0 || H <= 0 || bq <= 0 || L <= 0) {
        return;
    }
    if (min_key != NULL && (q0 < 0 || q0 + bq > T)) {
        return;
    }
    int64_t N = B * H * bq;
    AttnSoftmaxFwdArgs args = {scores, min_key, H, T, bq, L, q0, k_min, window, scale};
    int nw = choose_workers(N, N * L, num_threads);
    run_parallel(nw, N, attn_softmax_fwd_worker, &args);
}

typedef struct {
    const float *probs;
    float *d_buf;
    const int64_t *min_key;
    int64_t H;
    int64_t T;
    int64_t bq;
    int64_t L;
    int64_t q0;
    int64_t k_min;
    int64_t window;
    float scale;
} AttnSoftmaxBwdArgs;

static void attn_softmax_bwd_worker(int tid, int nw, int64_t r0, int64_t r1, void *arg) {
    (void)tid;
    (void)nw;
    const AttnSoftmaxBwdArgs *a = (const AttnSoftmaxBwdArgs *)arg;
    const int64_t *min_key = a->min_key;
    const int64_t H = a->H;
    const int64_t T = a->T;
    const int64_t bq = a->bq;
    const int64_t L = a->L;
    const int64_t q0 = a->q0;
    const int64_t k_min = a->k_min;
    const int64_t window = a->window;
    const float scale = a->scale;
    const __m256 vscale = _mm256_set1_ps(scale);

    for (int64_t idx = r0; idx < r1; idx++) {
        int64_t r = idx % bq;
        int64_t qi = q0 + r;
        int64_t left = qi - window;
        if (min_key != NULL) {
            int64_t b = (idx / bq) / H;
            int64_t mk = min_key[b * T + qi];
            if (mk > left) {
                left = mk;
            }
        }
        int64_t c_lo = left - k_min;
        if (c_lo < 0) {
            c_lo = 0;
        }
        int64_t c_hi = qi - k_min + 1;
        if (c_hi > L) {
            c_hi = L;
        }
        const float *p_row = a->probs + idx * L;
        float *d_row = a->d_buf + idx * L;
        if (c_lo >= c_hi) {
            memset(d_row, 0, (size_t)L * sizeof(float));
            continue;
        }
        if (c_lo > 0) {
            memset(d_row, 0, (size_t)c_lo * sizeof(float));
        }
        if (c_hi < L) {
            memset(d_row + c_hi, 0, (size_t)(L - c_hi) * sizeof(float));
        }

        __m256d dot_lo = _mm256_setzero_pd();
        __m256d dot_hi = _mm256_setzero_pd();
        double dot_tail = 0.0;
        int64_t c = c_lo;
        for (; c + 8 <= c_hi; c += 8) {
            fmadd_f32_to_f64_pair(_mm256_loadu_ps(p_row + c), _mm256_loadu_ps(d_row + c), &dot_lo, &dot_hi);
        }
        for (; c < c_hi; c++) {
            dot_tail += (double)p_row[c] * (double)d_row[c];
        }
        float dot = (float)(hsum256d(dot_lo) + hsum256d(dot_hi) + dot_tail);
        __m256 vdot = _mm256_set1_ps(dot);

        c = c_lo;
        for (; c + 8 <= c_hi; c += 8) {
            __m256 vp = _mm256_loadu_ps(p_row + c);
            __m256 vd = _mm256_loadu_ps(d_row + c);
            _mm256_storeu_ps(d_row + c, _mm256_mul_ps(_mm256_mul_ps(vp, _mm256_sub_ps(vd, vdot)), vscale));
        }
        for (; c < c_hi; c++) {
            d_row[c] = p_row[c] * (d_row[c] - dot) * scale;
        }
    }
}

void attn_softmax_bwd_doc_inplace_f32(
    const float *probs,
    float *d_buf,
    const int64_t *min_key,
    int64_t B,
    int64_t H,
    int64_t T,
    int64_t bq,
    int64_t L,
    int64_t q0,
    int64_t k_min,
    int64_t window,
    float scale,
    int num_threads
) {
    if (B <= 0 || H <= 0 || bq <= 0 || L <= 0) {
        return;
    }
    if (min_key != NULL && (q0 < 0 || q0 + bq > T)) {
        return;
    }
    int64_t N = B * H * bq;
    AttnSoftmaxBwdArgs args = {probs, d_buf, min_key, H, T, bq, L, q0, k_min, window, scale};
    int nw = choose_workers(N, N * L, num_threads);
    run_parallel(nw, N, attn_softmax_bwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *x0;
    float a;
    float b;
    float *out;
} ResidualMixFwdArgs;

static void residual_mix_fwd_worker(int tid, int nw, int64_t i0, int64_t i1, void *arg) {
    (void)tid;
    (void)nw;
    const ResidualMixFwdArgs *p = (const ResidualMixFwdArgs *)arg;
    const float *x = p->x;
    const float *x0 = p->x0;
    float *out = p->out;
    const float fa = p->a;
    const float fb = p->b;
    const __m256 va = _mm256_set1_ps(fa);
    const __m256 vb = _mm256_set1_ps(fb);
    int64_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        __m256 r0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),     _mm256_mul_ps(vb, _mm256_loadu_ps(x0 + i)));
        __m256 r1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8), _mm256_mul_ps(vb, _mm256_loadu_ps(x0 + i + 8)));
        _mm256_storeu_ps(out + i,     r0);
        _mm256_storeu_ps(out + i + 8, r1);
    }
    for (; i + 8 <= i1; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_mul_ps(vb, _mm256_loadu_ps(x0 + i))));
    }
    for (; i < i1; i++) {
        out[i] = fa * x[i] + fb * x0[i];
    }
}

void residual_mix_fwd_f32(
    const float *x,
    const float *x0,
    float a,
    float b,
    float *out,
    int64_t N,
    int num_threads
) {
    if (N <= 0) {
        return;
    }
    ResidualMixFwdArgs args = {x, x0, a, b, out};
    int nw = choose_workers(N / 1024 + 1, N, num_threads);
    run_parallel(nw, N, residual_mix_fwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *x0;
    const float *go;
    float a;
    float b;
    float *gx;
    float *gx0;
    double *da_partials;
    double *db_partials;
} ResidualMixBwdArgs;

static void residual_mix_bwd_worker(int tid, int nw, int64_t i0, int64_t i1, void *arg) {
    (void)nw;
    const ResidualMixBwdArgs *p = (const ResidualMixBwdArgs *)arg;
    const float *x = p->x;
    const float *x0 = p->x0;
    const float *go = p->go;
    float *gx = p->gx;
    float *gx0 = p->gx0;
    const float fa = p->a;
    const float fb = p->b;
    const __m256 va = _mm256_set1_ps(fa);
    const __m256 vb = _mm256_set1_ps(fb);
    const int want_x = gx != NULL;
    const int want_x0 = gx0 != NULL;
    const int want_a = p->da_partials != NULL;
    const int want_b = p->db_partials != NULL;

    __m256d da_lo = _mm256_setzero_pd(), da_hi = _mm256_setzero_pd();
    __m256d db_lo = _mm256_setzero_pd(), db_hi = _mm256_setzero_pd();
    double da_tail = 0.0, db_tail = 0.0;
    int64_t i = i0;

    if (want_x && want_x0 && want_a && want_b) {
        for (; i + 16 <= i1; i += 16) {
            __m256 g0 = _mm256_loadu_ps(go + i);
            __m256 g1 = _mm256_loadu_ps(go + i + 8);
            _mm256_storeu_ps(gx + i,      _mm256_mul_ps(va, g0));
            _mm256_storeu_ps(gx + i + 8,  _mm256_mul_ps(va, g1));
            _mm256_storeu_ps(gx0 + i,     _mm256_mul_ps(vb, g0));
            _mm256_storeu_ps(gx0 + i + 8, _mm256_mul_ps(vb, g1));
            fmadd_f32_to_f64_pair(g0, _mm256_loadu_ps(x + i),      &da_lo, &da_hi);
            fmadd_f32_to_f64_pair(g1, _mm256_loadu_ps(x + i + 8),  &da_lo, &da_hi);
            fmadd_f32_to_f64_pair(g0, _mm256_loadu_ps(x0 + i),     &db_lo, &db_hi);
            fmadd_f32_to_f64_pair(g1, _mm256_loadu_ps(x0 + i + 8), &db_lo, &db_hi);
        }
    }
    for (; i + 8 <= i1; i += 8) {
        __m256 vg = _mm256_loadu_ps(go + i);
        if (want_x) {
            _mm256_storeu_ps(gx + i, _mm256_mul_ps(va, vg));
        }
        if (want_x0) {
            _mm256_storeu_ps(gx0 + i, _mm256_mul_ps(vb, vg));
        }
        if (want_a) {
            fmadd_f32_to_f64_pair(vg, _mm256_loadu_ps(x + i), &da_lo, &da_hi);
        }
        if (want_b) {
            fmadd_f32_to_f64_pair(vg, _mm256_loadu_ps(x0 + i), &db_lo, &db_hi);
        }
    }
    for (; i < i1; i++) {
        float fg = go[i];
        if (want_x) {
            gx[i] = fa * fg;
        }
        if (want_x0) {
            gx0[i] = fb * fg;
        }
        if (want_a) {
            da_tail += (double)fg * (double)x[i];
        }
        if (want_b) {
            db_tail += (double)fg * (double)x0[i];
        }
    }
    if (want_a) {
        p->da_partials[tid] = hsum256d(da_lo) + hsum256d(da_hi) + da_tail;
    }
    if (want_b) {
        p->db_partials[tid] = hsum256d(db_lo) + hsum256d(db_hi) + db_tail;
    }
}

void residual_mix_bwd_f32(
    const float *x,
    const float *x0,
    const float *go,
    float a,
    float b,
    float *gx,
    float *gx0,
    float *ga,
    float *gb,
    int64_t N,
    int num_threads
) {
    if (N <= 0) {
        if (ga) {
            *ga = 0.0f;
        }
        if (gb) {
            *gb = 0.0f;
        }
        return;
    }
    if (!gx && !gx0 && !ga && !gb) {
        return;
    }
    int nw = choose_workers(N / 1024 + 1, N, num_threads);
    double da_stack[MAX_WORKERS] = {0};
    double db_stack[MAX_WORKERS] = {0};
    ResidualMixBwdArgs args = {
        x, x0, go, a, b, gx, gx0,
        ga ? da_stack : NULL,
        gb ? db_stack : NULL,
    };
    run_parallel(nw, N, residual_mix_bwd_worker, &args);
    if (ga) {
        double total = 0.0;
        for (int t = 0; t < nw; t++) {
            total += da_stack[t];
        }
        *ga = (float)total;
    }
    if (gb) {
        double total = 0.0;
        for (int t = 0; t < nw; t++) {
            total += db_stack[t];
        }
        *gb = (float)total;
    }
}

typedef struct {
    const float *x;
    float *out;
    float *inv_rms;
    int64_t C;
    float eps;
} RmsNormFwdArgs;

static void rms_norm_fwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)tid;
    (void)nw;
    const RmsNormFwdArgs *a = (const RmsNormFwdArgs *)arg;
    const int64_t C = a->C;
    const double inv_c = 1.0 / (double)C;
    const double eps = (double)a->eps;
    float *inv_out = a->inv_rms;

    for (int64_t n = n0; n < n1; n++) {
        const float *xr = a->x + n * C;
        float *orow = a->out + n * C;
        __m256d s_lo = _mm256_setzero_pd(), s_hi = _mm256_setzero_pd();
        double s_tail = 0.0;
        int64_t c = 0;
        for (; c + 8 <= C; c += 8) {
            __m256 vx = _mm256_loadu_ps(xr + c);
            fmadd_f32_to_f64_pair(vx, vx, &s_lo, &s_hi);
        }
        for (; c < C; c++) {
            double v = (double)xr[c];
            s_tail += v * v;
        }
        double sum_sq = hsum256d(s_lo) + hsum256d(s_hi) + s_tail;
        float inv = (float)(1.0 / sqrt(sum_sq * inv_c + eps));
        if (inv_out) {
            inv_out[n] = inv;
        }
        __m256 vinv = _mm256_set1_ps(inv);
        c = 0;
        for (; c + 16 <= C; c += 16) {
            _mm256_storeu_ps(orow + c,     _mm256_mul_ps(_mm256_loadu_ps(xr + c),     vinv));
            _mm256_storeu_ps(orow + c + 8, _mm256_mul_ps(_mm256_loadu_ps(xr + c + 8), vinv));
        }
        for (; c + 8 <= C; c += 8) {
            _mm256_storeu_ps(orow + c, _mm256_mul_ps(_mm256_loadu_ps(xr + c), vinv));
        }
        for (; c < C; c++) {
            orow[c] = xr[c] * inv;
        }
    }
}

void rms_norm_fwd_f32(
    const float *x,
    float *out,
    float *inv_rms,
    int64_t N,
    int64_t C,
    float eps,
    int num_threads
) {
    if (N <= 0 || C <= 0) {
        return;
    }
    RmsNormFwdArgs args = {x, out, inv_rms, C, eps};
    int nw = choose_workers(N, N * C, num_threads);
    run_parallel(nw, N, rms_norm_fwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *inv_rms;
    const float *go;
    float *gx;
    int64_t C;
} RmsNormBwdArgs;

static void rms_norm_bwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)tid;
    (void)nw;
    const RmsNormBwdArgs *a = (const RmsNormBwdArgs *)arg;
    const int64_t C = a->C;
    const double inv_c = 1.0 / (double)C;

    for (int64_t n = n0; n < n1; n++) {
        const float *xr = a->x + n * C;
        const float *gor = a->go + n * C;
        float *gxr = a->gx + n * C;
        __m256d d_lo = _mm256_setzero_pd(), d_hi = _mm256_setzero_pd();
        double d_tail = 0.0;
        int64_t c = 0;
        for (; c + 8 <= C; c += 8) {
            fmadd_f32_to_f64_pair(_mm256_loadu_ps(gor + c), _mm256_loadu_ps(xr + c), &d_lo, &d_hi);
        }
        for (; c < C; c++) {
            d_tail += (double)gor[c] * (double)xr[c];
        }
        double dot = hsum256d(d_lo) + hsum256d(d_hi) + d_tail;
        double inv = (double)a->inv_rms[n];
        float invf = (float)inv;
        float coeff = (float)(-(inv * inv * inv) * dot * inv_c);
        __m256 vinv = _mm256_set1_ps(invf);
        __m256 vcoeff = _mm256_set1_ps(coeff);
        c = 0;
        for (; c + 16 <= C; c += 16) {
            __m256 g0 = _mm256_fmadd_ps(vcoeff, _mm256_loadu_ps(xr + c),     _mm256_mul_ps(vinv, _mm256_loadu_ps(gor + c)));
            __m256 g1 = _mm256_fmadd_ps(vcoeff, _mm256_loadu_ps(xr + c + 8), _mm256_mul_ps(vinv, _mm256_loadu_ps(gor + c + 8)));
            _mm256_storeu_ps(gxr + c,     g0);
            _mm256_storeu_ps(gxr + c + 8, g1);
        }
        for (; c + 8 <= C; c += 8) {
            _mm256_storeu_ps(gxr + c, _mm256_fmadd_ps(vcoeff, _mm256_loadu_ps(xr + c), _mm256_mul_ps(vinv, _mm256_loadu_ps(gor + c))));
        }
        for (; c < C; c++) {
            gxr[c] = invf * gor[c] + coeff * xr[c];
        }
    }
}

void rms_norm_bwd_f32(
    const float *x,
    const float *inv_rms,
    const float *go,
    float *gx,
    int64_t N,
    int64_t C,
    int num_threads
) {
    if (N <= 0 || C <= 0) {
        return;
    }
    RmsNormBwdArgs args = {x, inv_rms, go, gx, C};
    int nw = choose_workers(N, N * C, num_threads);
    run_parallel(nw, N, rms_norm_bwd_worker, &args);
}

typedef struct {
    const float *x;
    const float *cos_tab;
    const float *sin_tab;
    float *out;
    float *inv_rms;
    float *scratch;
    int64_t T;
    int64_t H;
    int64_t d;
    float eps;
} RopeRmsFwdArgs;

static void rope_rms_fwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)nw;
    const RopeRmsFwdArgs *a = (const RopeRmsFwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t H = a->H;
    const int64_t d = a->d;
    const int64_t D = 2 * d;
    const double inv_D = 1.0 / (double)D;
    const double eps = (double)a->eps;
    float *r1_buf = a->scratch + (int64_t)tid * D;
    float *r2_buf = r1_buf + d;
    float *inv_out = a->inv_rms;

    for (int64_t n = n0; n < n1; n++) {
        int64_t t = (n / H) % T;
        const float *cr = a->cos_tab + t * d;
        const float *sr = a->sin_tab + t * d;
        const float *x1 = a->x + n * D;
        const float *x2 = x1 + d;
        float *o1 = a->out + n * D;
        float *o2 = o1 + d;

        __m256d s_lo = _mm256_setzero_pd(), s_hi = _mm256_setzero_pd();
        double s_tail = 0.0;
        int64_t k = 0;
        for (; k + 8 <= d; k += 8) {
            __m256 vx1 = _mm256_loadu_ps(x1 + k);
            __m256 vx2 = _mm256_loadu_ps(x2 + k);
            __m256 vc = _mm256_loadu_ps(cr + k);
            __m256 vs = _mm256_loadu_ps(sr + k);
            __m256 vr1 = _mm256_fmadd_ps(vx1, vc, _mm256_mul_ps(vx2, vs));
            __m256 vr2 = _mm256_fnmadd_ps(vx1, vs, _mm256_mul_ps(vx2, vc));
            _mm256_storeu_ps(r1_buf + k, vr1);
            _mm256_storeu_ps(r2_buf + k, vr2);
            fmadd_f32_to_f64_pair(vr1, vr1, &s_lo, &s_hi);
            fmadd_f32_to_f64_pair(vr2, vr2, &s_lo, &s_hi);
        }
        for (; k < d; k++) {
            float fr1 = x1[k] * cr[k] + x2[k] * sr[k];
            float fr2 = -x1[k] * sr[k] + x2[k] * cr[k];
            r1_buf[k] = fr1;
            r2_buf[k] = fr2;
            s_tail += (double)fr1 * (double)fr1 + (double)fr2 * (double)fr2;
        }
        double sum_sq = hsum256d(s_lo) + hsum256d(s_hi) + s_tail;
        float inv = (float)(1.0 / sqrt(sum_sq * inv_D + eps));
        if (inv_out) {
            inv_out[n] = inv;
        }
        __m256 vinv = _mm256_set1_ps(inv);
        k = 0;
        for (; k + 8 <= d; k += 8) {
            _mm256_storeu_ps(o1 + k, _mm256_mul_ps(_mm256_loadu_ps(r1_buf + k), vinv));
            _mm256_storeu_ps(o2 + k, _mm256_mul_ps(_mm256_loadu_ps(r2_buf + k), vinv));
        }
        for (; k < d; k++) {
            o1[k] = r1_buf[k] * inv;
            o2[k] = r2_buf[k] * inv;
        }
    }
}

int rope_rms_norm_fwd_f32(
    const float *x,
    const float *cos_tab,
    const float *sin_tab,
    float *out,
    float *inv_rms,
    int64_t B,
    int64_t T,
    int64_t H,
    int64_t d,
    float eps,
    int num_threads
) {
    int64_t N = B * T * H;
    if (N <= 0 || d <= 0) {
        return OPS_OK;
    }
    int64_t D = 2 * d;
    int nw = choose_workers(N, N * D, num_threads);
    float stack_buf[4096];
    float *scratch = stack_buf;
    if ((int64_t)nw * D > 4096) {
        scratch = (float *)malloc((size_t)((int64_t)nw * D) * sizeof(float));
        if (!scratch) {
            return OPS_ERR_NOMEM;
        }
    }
    RopeRmsFwdArgs args = {x, cos_tab, sin_tab, out, inv_rms, scratch, T, H, d, eps};
    run_parallel(nw, N, rope_rms_fwd_worker, &args);
    if (scratch != stack_buf) {
        free(scratch);
    }
    return OPS_OK;
}

typedef struct {
    const float *x;
    const float *cos_tab;
    const float *sin_tab;
    const float *inv_rms;
    const float *go;
    float *gx;
    float *scratch;
    int64_t T;
    int64_t H;
    int64_t d;
} RopeRmsBwdArgs;

static void rope_rms_bwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)nw;
    const RopeRmsBwdArgs *a = (const RopeRmsBwdArgs *)arg;
    const int64_t T = a->T;
    const int64_t H = a->H;
    const int64_t d = a->d;
    const int64_t D = 2 * d;
    const double inv_D = 1.0 / (double)D;
    float *r1_buf = a->scratch + (int64_t)tid * D;
    float *r2_buf = r1_buf + d;

    for (int64_t n = n0; n < n1; n++) {
        int64_t t = (n / H) % T;
        const float *cr = a->cos_tab + t * d;
        const float *sr = a->sin_tab + t * d;
        const float *x1 = a->x + n * D;
        const float *x2 = x1 + d;
        const float *go1 = a->go + n * D;
        const float *go2 = go1 + d;
        float *gx1 = a->gx + n * D;
        float *gx2 = gx1 + d;

        __m256d d_lo = _mm256_setzero_pd(), d_hi = _mm256_setzero_pd();
        double d_tail = 0.0;
        int64_t k = 0;
        for (; k + 8 <= d; k += 8) {
            __m256 vx1 = _mm256_loadu_ps(x1 + k);
            __m256 vx2 = _mm256_loadu_ps(x2 + k);
            __m256 vc = _mm256_loadu_ps(cr + k);
            __m256 vs = _mm256_loadu_ps(sr + k);
            __m256 vr1 = _mm256_fmadd_ps(vx1, vc, _mm256_mul_ps(vx2, vs));
            __m256 vr2 = _mm256_fnmadd_ps(vx1, vs, _mm256_mul_ps(vx2, vc));
            _mm256_storeu_ps(r1_buf + k, vr1);
            _mm256_storeu_ps(r2_buf + k, vr2);
            fmadd_f32_to_f64_pair(_mm256_loadu_ps(go1 + k), vr1, &d_lo, &d_hi);
            fmadd_f32_to_f64_pair(_mm256_loadu_ps(go2 + k), vr2, &d_lo, &d_hi);
        }
        for (; k < d; k++) {
            float fr1 = x1[k] * cr[k] + x2[k] * sr[k];
            float fr2 = -x1[k] * sr[k] + x2[k] * cr[k];
            r1_buf[k] = fr1;
            r2_buf[k] = fr2;
            d_tail += (double)go1[k] * (double)fr1 + (double)go2[k] * (double)fr2;
        }
        double dot = hsum256d(d_lo) + hsum256d(d_hi) + d_tail;
        double inv = (double)a->inv_rms[n];
        float invf = (float)inv;
        float coeff = (float)(-(inv * inv * inv) * dot * inv_D);
        __m256 vinv = _mm256_set1_ps(invf);
        __m256 vcoeff = _mm256_set1_ps(coeff);

        k = 0;
        for (; k + 8 <= d; k += 8) {
            __m256 dr1 = _mm256_fmadd_ps(vcoeff, _mm256_loadu_ps(r1_buf + k), _mm256_mul_ps(vinv, _mm256_loadu_ps(go1 + k)));
            __m256 dr2 = _mm256_fmadd_ps(vcoeff, _mm256_loadu_ps(r2_buf + k), _mm256_mul_ps(vinv, _mm256_loadu_ps(go2 + k)));
            __m256 vc = _mm256_loadu_ps(cr + k);
            __m256 vs = _mm256_loadu_ps(sr + k);
            _mm256_storeu_ps(gx1 + k, _mm256_fnmadd_ps(dr2, vs, _mm256_mul_ps(dr1, vc)));
            _mm256_storeu_ps(gx2 + k, _mm256_fmadd_ps(dr1, vs, _mm256_mul_ps(dr2, vc)));
        }
        for (; k < d; k++) {
            float fdr1 = invf * go1[k] + coeff * r1_buf[k];
            float fdr2 = invf * go2[k] + coeff * r2_buf[k];
            gx1[k] = fdr1 * cr[k] - fdr2 * sr[k];
            gx2[k] = fdr1 * sr[k] + fdr2 * cr[k];
        }
    }
}

int rope_rms_norm_bwd_f32(
    const float *x,
    const float *cos_tab,
    const float *sin_tab,
    const float *inv_rms,
    const float *go,
    float *gx,
    int64_t B,
    int64_t T,
    int64_t H,
    int64_t d,
    int num_threads
) {
    int64_t N = B * T * H;
    if (N <= 0 || d <= 0) {
        return OPS_OK;
    }
    int64_t D = 2 * d;
    int nw = choose_workers(N, N * D, num_threads);
    float stack_buf[4096];
    float *scratch = stack_buf;
    if ((int64_t)nw * D > 4096) {
        scratch = (float *)malloc((size_t)((int64_t)nw * D) * sizeof(float));
        if (!scratch) {
            return OPS_ERR_NOMEM;
        }
    }
    RopeRmsBwdArgs args = {x, cos_tab, sin_tab, inv_rms, go, gx, scratch, T, H, d};
    run_parallel(nw, N, rope_rms_bwd_worker, &args);
    if (scratch != stack_buf) {
        free(scratch);
    }
    return OPS_OK;
}

typedef struct {
    const float *fc;
    float *out;
    float *inv_rms;
    float *scratch;
    int64_t H;
    float eps;
} SwigluRmsFwdArgs;

static void swiglu_rms_fwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)nw;
    const SwigluRmsFwdArgs *a = (const SwigluRmsFwdArgs *)arg;
    const int64_t H = a->H;
    const int64_t H2 = 2 * H;
    const double inv_H = 1.0 / (double)H;
    const double eps = (double)a->eps;
    float *hbuf = a->scratch + (int64_t)tid * H;
    float *inv_out = a->inv_rms;

    for (int64_t n = n0; n < n1; n++) {
        const float *gate = a->fc + n * H2;
        const float *val = gate + H;
        float *orow = a->out + n * H;

        __m256d s_lo = _mm256_setzero_pd(), s_hi = _mm256_setzero_pd();
        double s_tail = 0.0;
        int64_t c = 0;
        for (; c + 8 <= H; c += 8) {
            __m256 vg = _mm256_loadu_ps(gate + c);
            __m256 vv = _mm256_loadu_ps(val + c);
            __m256 vsig = fast_sigmoid_avx2(vg);
            __m256 vh = _mm256_mul_ps(_mm256_mul_ps(vg, vsig), vv);
            _mm256_storeu_ps(hbuf + c, vh);
            fmadd_f32_to_f64_pair(vh, vh, &s_lo, &s_hi);
        }
        for (; c < H; c++) {
            float fh = (gate[c] * sigmoid_scalar(gate[c])) * val[c];
            hbuf[c] = fh;
            s_tail += (double)fh * (double)fh;
        }
        double sum_sq = hsum256d(s_lo) + hsum256d(s_hi) + s_tail;
        float inv = (float)(1.0 / sqrt(sum_sq * inv_H + eps));
        if (inv_out) {
            inv_out[n] = inv;
        }
        __m256 vinv = _mm256_set1_ps(inv);
        c = 0;
        for (; c + 8 <= H; c += 8) {
            _mm256_storeu_ps(orow + c, _mm256_mul_ps(_mm256_loadu_ps(hbuf + c), vinv));
        }
        for (; c < H; c++) {
            orow[c] = hbuf[c] * inv;
        }
    }
}

int swiglu_rms_norm_fwd_f32(
    const float *fc,
    float *out,
    float *inv_rms,
    int64_t N,
    int64_t H,
    float eps,
    int num_threads
) {
    if (N <= 0 || H <= 0) {
        return OPS_OK;
    }
    int nw = choose_workers(N, N * 2 * H, num_threads);
    float stack_buf[4096];
    float *scratch = stack_buf;
    if ((int64_t)nw * H > 4096) {
        scratch = (float *)malloc((size_t)((int64_t)nw * H) * sizeof(float));
        if (!scratch) {
            return OPS_ERR_NOMEM;
        }
    }
    SwigluRmsFwdArgs args = {fc, out, inv_rms, scratch, H, eps};
    run_parallel(nw, N, swiglu_rms_fwd_worker, &args);
    if (scratch != stack_buf) {
        free(scratch);
    }
    return OPS_OK;
}

typedef struct {
    const float *fc;
    const float *inv_rms;
    const float *go;
    float *grad_fc;
    float *scratch;
    int64_t H;
} SwigluRmsBwdArgs;

static void swiglu_rms_bwd_worker(int tid, int nw, int64_t n0, int64_t n1, void *arg) {
    (void)nw;
    const SwigluRmsBwdArgs *a = (const SwigluRmsBwdArgs *)arg;
    const int64_t H = a->H;
    const int64_t H2 = 2 * H;
    const double inv_H = 1.0 / (double)H;
    const __m256 one = _mm256_set1_ps(1.0f);
    float *sig_buf = a->scratch + (int64_t)tid * H2;
    float *h_buf = sig_buf + H;

    for (int64_t n = n0; n < n1; n++) {
        const float *gate = a->fc + n * H2;
        const float *val = gate + H;
        const float *gor = a->go + n * H;
        float *dgate = a->grad_fc + n * H2;
        float *dval = dgate + H;

        __m256d d_lo = _mm256_setzero_pd(), d_hi = _mm256_setzero_pd();
        double d_tail = 0.0;
        int64_t c = 0;
        for (; c + 8 <= H; c += 8) {
            __m256 vg = _mm256_loadu_ps(gate + c);
            __m256 vv = _mm256_loadu_ps(val + c);
            __m256 vsig = fast_sigmoid_avx2(vg);
            __m256 vh = _mm256_mul_ps(_mm256_mul_ps(vg, vsig), vv);
            _mm256_storeu_ps(sig_buf + c, vsig);
            _mm256_storeu_ps(h_buf + c, vh);
            fmadd_f32_to_f64_pair(_mm256_loadu_ps(gor + c), vh, &d_lo, &d_hi);
        }
        for (; c < H; c++) {
            float fsig = sigmoid_scalar(gate[c]);
            float fh = (gate[c] * fsig) * val[c];
            sig_buf[c] = fsig;
            h_buf[c] = fh;
            d_tail += (double)gor[c] * (double)fh;
        }
        double dot = hsum256d(d_lo) + hsum256d(d_hi) + d_tail;
        double inv = (double)a->inv_rms[n];
        float invf = (float)inv;
        float coeff = (float)(-(inv * inv * inv) * dot * inv_H);
        __m256 vinv = _mm256_set1_ps(invf);
        __m256 vcoeff = _mm256_set1_ps(coeff);

        c = 0;
        for (; c + 8 <= H; c += 8) {
            __m256 vg = _mm256_loadu_ps(gate + c);
            __m256 vv = _mm256_loadu_ps(val + c);
            __m256 vsig = _mm256_loadu_ps(sig_buf + c);
            __m256 vsilu = _mm256_mul_ps(vg, vsig);
            __m256 vdh = _mm256_fmadd_ps(vcoeff, _mm256_loadu_ps(h_buf + c), _mm256_mul_ps(vinv, _mm256_loadu_ps(gor + c)));
            __m256 vdsilu = _mm256_fmadd_ps(vsilu, _mm256_sub_ps(one, vsig), vsig);
            _mm256_storeu_ps(dgate + c, _mm256_mul_ps(_mm256_mul_ps(vdh, vv), vdsilu));
            _mm256_storeu_ps(dval + c, _mm256_mul_ps(vdh, vsilu));
        }
        for (; c < H; c++) {
            float fg = gate[c];
            float fsig = sig_buf[c];
            float fsilu = fg * fsig;
            float fdh = invf * gor[c] + coeff * h_buf[c];
            dgate[c] = fdh * val[c] * (fsig + fsilu * (1.0f - fsig));
            dval[c] = fdh * fsilu;
        }
    }
}

int swiglu_rms_norm_bwd_f32(
    const float *fc,
    const float *inv_rms,
    const float *go,
    float *grad_fc,
    int64_t N,
    int64_t H,
    int num_threads
) {
    if (N <= 0 || H <= 0) {
        return OPS_OK;
    }
    int nw = choose_workers(N, N * 2 * H, num_threads);
    float stack_buf[4096];
    float *scratch = stack_buf;
    if ((int64_t)nw * 2 * H > 4096) {
        scratch = (float *)malloc((size_t)((int64_t)nw * 2 * H) * sizeof(float));
        if (!scratch) {
            return OPS_ERR_NOMEM;
        }
    }
    SwigluRmsBwdArgs args = {fc, inv_rms, go, grad_fc, scratch, H};
    run_parallel(nw, N, swiglu_rms_bwd_worker, &args);
    if (scratch != stack_buf) {
        free(scratch);
    }
    return OPS_OK;
}

static inline void matvec_4rows_avx2(const float *W, const float *x, float *out, int64_t M, int64_t C) {
    int64_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float *w0 = W + (m + 0) * C;
        const float *w1 = W + (m + 1) * C;
        const float *w2 = W + (m + 2) * C;
        const float *w3 = W + (m + 3) * C;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int64_t c = 0;
        for (; c + 8 <= C; c += 8) {
            __m256 vx = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
        }
        double s0 = hsum256_to_double(a0);
        double s1 = hsum256_to_double(a1);
        double s2 = hsum256_to_double(a2);
        double s3 = hsum256_to_double(a3);
        for (; c < C; c++) {
            double vx = (double)x[c];
            s0 += (double)w0[c] * vx;
            s1 += (double)w1[c] * vx;
            s2 += (double)w2[c] * vx;
            s3 += (double)w3[c] * vx;
        }
        out[m + 0] = (float)s0;
        out[m + 1] = (float)s1;
        out[m + 2] = (float)s2;
        out[m + 3] = (float)s3;
    }
    for (; m < M; m++) {
        const float *wm = W + m * C;
        __m256 acc = _mm256_setzero_ps();
        int64_t c = 0;
        for (; c + 8 <= C; c += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wm + c), _mm256_loadu_ps(x + c), acc);
        }
        double s = hsum256_to_double(acc);
        for (; c < C; c++) {
            s += (double)wm[c] * (double)x[c];
        }
        out[m] = (float)s;
    }
}

typedef struct {
    const float *x;
    const float *root_logp;
    const float *const *tail_weights;
    float *out;
    int64_t M;
    int64_t C;
    float slope;
    int has_slope;
} HierFullArgs;

static void hier_full_worker(int tid, int nw, int64_t g0, int64_t g1, void *arg) {
    (void)tid;
    (void)nw;
    const HierFullArgs *a = (const HierFullArgs *)arg;
    const float *x = a->x;
    const int64_t M = a->M;
    const int64_t C = a->C;
    const float slope = a->slope;
    const int has_slope = a->has_slope;
    const __m256 vslope = _mm256_set1_ps(slope);
    const __m256 zero = _mm256_setzero_ps();

    for (int64_t g = g0; g < g1; g++) {
        float *dst = a->out + g * M;
        matvec_4rows_avx2(a->tail_weights[g], x, dst, M, C);

        __m256 vmax = _mm256_set1_ps(-INFINITY);
        int64_t m = 0;
        if (has_slope) {
            for (; m + 8 <= M; m += 8) {
                __m256 v = _mm256_loadu_ps(dst + m);
                __m256 mask = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
                v = _mm256_blendv_ps(_mm256_mul_ps(v, vslope), v, mask);
                _mm256_storeu_ps(dst + m, v);
                vmax = _mm256_max_ps(vmax, v);
            }
        } else {
            for (; m + 8 <= M; m += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(dst + m));
            }
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vmax);
        float max_v = -INFINITY;
        for (int k = 0; k < 8; k++) {
            if (isnan(tmp[k]) || tmp[k] > max_v) {
                max_v = tmp[k];
            }
        }
        for (; m < M; m++) {
            float v = dst[m];
            if (has_slope && !(v > 0.0f)) {
                v *= slope;
                dst[m] = v;
            }
            if (isnan(v) || v > max_v) {
                max_v = v;
            }
        }

        __m256 vm = _mm256_set1_ps(max_v);
        __m256d s_lo = _mm256_setzero_pd(), s_hi = _mm256_setzero_pd();
        double s_tail = 0.0;
        m = 0;
        for (; m + 8 <= M; m += 8) {
            __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(dst + m), vm));
            s_lo = _mm256_add_pd(s_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            s_hi = _mm256_add_pd(s_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        }
        for (; m < M; m++) {
            s_tail += (double)expf(dst[m] - max_v);
        }
        double log_sum = log(hsum256d(s_lo) + hsum256d(s_hi) + s_tail);
        float shift = (float)((double)a->root_logp[g] - log_sum);
        __m256 vshift = _mm256_set1_ps(shift);
        m = 0;
        for (; m + 8 <= M; m += 8) {
            _mm256_storeu_ps(dst + m, _mm256_add_ps(_mm256_sub_ps(_mm256_loadu_ps(dst + m), vm), vshift));
        }
        for (; m < M; m++) {
            dst[m] = (dst[m] - max_v) + shift;
        }
    }
}

int hierarchical_full_logprobs_f32(
    const float *x,
    const float *router_logits,
    const float *const *tail_weights,
    int64_t G,
    int64_t M,
    int64_t C,
    float slope,
    int has_slope,
    float *out,
    int num_threads
) {
    if (G <= 0 || M <= 0 || C <= 0) {
        return OPS_OK;
    }
    float root_stack[256];
    float *root_logp = root_stack;
    if (G > 256) {
        root_logp = (float *)malloc((size_t)G * sizeof(float));
        if (!root_logp) {
            return OPS_ERR_NOMEM;
        }
    }
    float max_r = -INFINITY;
    for (int64_t g = 0; g < G; g++) {
        float v = router_logits[g];
        if (isnan(v) || v > max_r) {
            max_r = v;
        }
    }
    double sum_r = 0.0;
    for (int64_t g = 0; g < G; g++) {
        sum_r += exp((double)router_logits[g] - (double)max_r);
    }
    double log_sum_r = log(sum_r);
    for (int64_t g = 0; g < G; g++) {
        root_logp[g] = (float)(((double)router_logits[g] - (double)max_r) - log_sum_r);
    }

    HierFullArgs args = {x, root_logp, tail_weights, out, M, C, slope, has_slope};
    int nw = choose_workers(G, G * M * C, num_threads);
    run_parallel(nw, G, hier_full_worker, &args);

    if (root_logp != root_stack) {
        free(root_logp);
    }
    return OPS_OK;
}
