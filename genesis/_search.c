/* GENESIS program-search kernel (see genesis/search.py, which holds the pure-Python reference).
 *
 * Bottom-up enumeration of expressions over the innate primitives add/sub/mul/mod, with observational-
 * equivalence pruning, followed by scoring against the observed outputs. The semantics replicate
 * genesis.expressions.enumerate_programs and genesis.innate exactly:
 *   - add/sub/mul are exact integer operations, "undefined" outside [-1e18, 1e18];
 *   - mod is Python's remainder (sign of the divisor) by a constant > 1;
 *   - a candidate whose output on any observation is undefined is dropped;
 *   - candidates up to keep_all_upto nodes are all kept, larger ones only if their output signature is new;
 *   - enumeration order, commutativity and triviality pruning, candidate budget and counters are identical.
 * Deepening (only when nothing enumerated fits well) reaches larger expressions without enumerating them:
 * bias fits "e + r" and remainders "e % c" on the level two nodes below, and a meet-in-the-middle step that,
 * for each candidate A and operator, computes the output B must have (y - A, A - y, y + A, y / A) on a window
 * of observations and looks it up in a hash table of the enumerated signatures. When that lower level is not
 * enumerated either, an affine meet in the middle finds "(A op B) + c" by looking B up up to a constant shift
 * (window differences), c being fitted. Sizes grow by two (iterative deepening) until one explains the data.
 * Every hit is checked on all observations against the mismatch tolerance, so noisy observations inside one
 * window only cost a miss; it is kept only if it errs less often than every enumerated match and bias fit.
 * The kernel never allocates more than the caller-sized arena and only reads/writes caller buffers.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LIMIT 1000000000000000000LL
#define SAFE_ABS (1LL << 61) /* inputs are at most 2^61 (genesis.search._SAFE): differences fit in int64 */
enum { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_MOD = 3 };

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint64_t hash_row(const int64_t *row, int n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int t = 0; t < n; t++) {
        h ^= (uint64_t)row[t] * 0xff51afd7ed558ccdULL;
        h = ((h << 31) | (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
    }
    return h ^ (h >> 29);
}

typedef struct {
    int32_t *slots;  /* node index + 1, 0 = empty */
    uint64_t mask;
} table_t;

static int table_find(const table_t *tb, const uint64_t *hashes, const int64_t *sigs, int n,
                      const int64_t *row, uint64_t h) {
    for (uint64_t i = h & tb->mask;; i = (i + 1) & tb->mask) {
        int32_t s = tb->slots[i];
        if (!s) return 0;
        if (hashes[s - 1] == h && memcmp(sigs + (int64_t)(s - 1) * n, row, sizeof(int64_t) * (size_t)n) == 0)
            return 1;
    }
}

static void table_insert(table_t *tb, int32_t node, uint64_t h) {
    uint64_t i = h & tb->mask;
    while (tb->slots[i]) i = (i + 1) & tb->mask;
    tb->slots[i] = node + 1;
}

static int trivial(int op, int a_const, int64_t a_val, int b_const, int64_t b_val, int same) {
    if (a_const && b_const) return 1;
    if ((op == OP_ADD || op == OP_SUB) && b_const && b_val == 0) return 1;
    if (op == OP_ADD && a_const && a_val == 0) return 1;
    if (op == OP_MUL && ((a_const && (a_val == 0 || a_val == 1)) || (b_const && (b_val == 0 || b_val == 1)))) return 1;
    if (op == OP_SUB && same) return 1;
    if (op == OP_MOD && !(b_const && b_val > 1)) return 1;
    return 0;
}

/* Returns 1 and fills out[] if defined on every observation, else 0. */
static int apply(int op, const int64_t *a, const int64_t *b, int n, int64_t *out) {
    int64_t r;
    switch (op) {
    case OP_ADD:
        for (int t = 0; t < n; t++) {
            if (__builtin_add_overflow(a[t], b[t], &r) || r < -LIMIT || r > LIMIT) return 0;
            out[t] = r;
        }
        return 1;
    case OP_SUB:
        for (int t = 0; t < n; t++) {
            if (__builtin_sub_overflow(a[t], b[t], &r) || r < -LIMIT || r > LIMIT) return 0;
            out[t] = r;
        }
        return 1;
    case OP_MUL:
        for (int t = 0; t < n; t++) {
            if (__builtin_mul_overflow(a[t], b[t], &r) || r < -LIMIT || r > LIMIT) return 0;
            out[t] = r;
        }
        return 1;
    case OP_MOD:
        for (int t = 0; t < n; t++) {
            int64_t m = b[t];
            if (m <= 0) return 0;
            r = a[t] % m;
            out[t] = r < 0 ? r + m : r;
        }
        return 1;
    }
    return 0;
}

static int combine(int op, int64_t a, int64_t b, int64_t *out) {
    int64_t r;
    switch (op) {
    case OP_ADD: if (__builtin_add_overflow(a, b, &r) || r < -LIMIT || r > LIMIT) return 0; break;
    case OP_SUB: if (__builtin_sub_overflow(a, b, &r) || r < -LIMIT || r > LIMIT) return 0; break;
    case OP_MUL: if (__builtin_mul_overflow(a, b, &r) || r < -LIMIT || r > LIMIT) return 0; break;
    case OP_MOD: if (b <= 0) return 0; r = a % b; if (r < 0) r += b; break;
    default: return 0;
    }
    *out = r;
    return 1;
}

/* Mismatches of op(row_l, row_r) against ys over all observations, stopping once above tol. The operator is
 * dispatched once per call, not per observation; each element is computed exactly as combine() does. */
#define VERIFY_LOOP(EXPR)                                                                                      \
    for (int t = 0; t < n && bad <= tol; t++) {                                                                \
        int64_t v;                                                                                             \
        if (!(EXPR) || v != ys[t]) bad++;                                                                      \
    }
static int verify(int op, const int64_t *l, const int64_t *r, const int64_t *ys, int n, int tol) {
    int bad = 0;
    switch (op) {
    case OP_ADD: VERIFY_LOOP(!__builtin_add_overflow(l[t], r[t], &v) && v >= -LIMIT && v <= LIMIT) break;
    case OP_SUB: VERIFY_LOOP(!__builtin_sub_overflow(l[t], r[t], &v) && v >= -LIMIT && v <= LIMIT) break;
    case OP_MUL: VERIFY_LOOP(!__builtin_mul_overflow(l[t], r[t], &v) && v >= -LIMIT && v <= LIMIT) break;
    default:
        for (int t = 0; t < n && bad <= tol; t++) {
            int64_t v;
            if (!combine(op, l[t], r[t], &v) || v != ys[t]) bad++;
        }
    }
    return bad;
}

/* verify(OP_MOD, row, constant m > 1): a remainder lies in [0, m), so the observations outside it ("forced",
 * counted once per constant) are mismatches whatever the row; only the others (idx) are computed. Returns the
 * same count as verify whenever that count is <= tol, and a count > tol otherwise. */
static int verify_mod_const(const int64_t *l, int64_t m, const int32_t *idx, int n_idx, int forced,
                            const int64_t *ys, int tol) {
    int bad = forced;
    for (int i = 0; i < n_idx && bad <= tol; i++) {
        int t = idx[i];
        int64_t r = l[t] % m;
        if (r < 0) r += m;
        if (r != ys[t]) bad++;
    }
    return bad;
}

/* Mismatches of (op(row_l, row_r) + c) against ys, stopping once above tol. */
static int verify_affine(int op, const int64_t *l, const int64_t *r, int64_t c, const int64_t *ys, int n, int tol) {
    int bad = 0;
    for (int t = 0; t < n && bad <= tol; t++) {
        int64_t v, w;
        if (!combine(op, l[t], r[t], &v) || !combine(OP_ADD, v, c, &w) || w != ys[t]) bad++;
    }
    return bad;
}

#define CHAIN_MAX 64

/* One worker's share of the meet in the middle: candidates a in [a0, a1), results in enumeration order. */
typedef struct {
    const int64_t *sigs, *ys;
    int n, win_len, ds, top, affine, tol;
    const int32_t *rows, *node_size, *wslots, *wnext, *dslots, *dnext;
    const int8_t *is_const;
    const uint64_t *whash, *dhash;
    uint64_t wsize;
    const int *allowed_op;
    double t0, max_seconds;
} mitm_ctx;

typedef struct {
    const mitm_ctx *c;
    int64_t a0, a1, cap_left, count, size;
    int32_t *kind, *l, *r, *bad;
    int64_t *val;
    int64_t *need;
    int timed_out, failed, own; /* own: buffers belong to this job (parallel), not to the caller's arrays */
} mitm_job;

static int mitm_push(mitm_job *J, int op, int64_t l, int64_t r, int bad, int64_t val) {
    if (J->own && J->count == J->size) {
        int64_t ns = J->size ? J->size * 2 : 256;
        if (ns > J->cap_left) ns = J->cap_left;
        int32_t *k = (int32_t *)realloc(J->kind, sizeof(int32_t) * (size_t)ns);
        if (k) J->kind = k;
        int32_t *ll = (int32_t *)realloc(J->l, sizeof(int32_t) * (size_t)ns);
        if (ll) J->l = ll;
        int32_t *rr = (int32_t *)realloc(J->r, sizeof(int32_t) * (size_t)ns);
        if (rr) J->r = rr;
        int32_t *bb = (int32_t *)realloc(J->bad, sizeof(int32_t) * (size_t)ns);
        if (bb) J->bad = bb;
        int64_t *vv = (int64_t *)realloc(J->val, sizeof(int64_t) * (size_t)ns);
        if (vv) J->val = vv;
        if (!k || !ll || !rr || !bb || !vv) { J->failed = 1; return 0; }
        J->size = ns;
    }
    J->kind[J->count] = op; J->l[J->count] = (int32_t)l; J->r[J->count] = (int32_t)r;
    J->bad[J->count] = bad; J->val[J->count] = val; J->count++;
    return 1;
}

static void mitm_run(mitm_job *J) {
    const mitm_ctx *C = J->c;
    const int64_t *sigs = C->sigs, *ys = C->ys;
    const int n = C->n, win_len = C->win_len, ds = C->ds, top = C->top, affine = C->affine, tol = C->tol;
    const int32_t *rows = C->rows, *node_size = C->node_size, *wslots = C->wslots, *wnext = C->wnext;
    const int32_t *dslots = C->dslots, *dnext = C->dnext;
    const int8_t *is_const = C->is_const;
    const uint64_t *whash = C->whash, *dhash = C->dhash;
    const uint64_t wsize = C->wsize;
    const int *allowed_op = C->allowed_op;
    int64_t *need = J->need;
    for (int64_t a = J->a0; a < J->a1 && J->count < J->cap_left; a++) {
                    if ((a & 1023) == 0 && now_s() - C->t0 > C->max_seconds) { J->timed_out = 1; break; }
                    int sa = node_size[a];
                    const int64_t *A = sigs + a * n;
                    int want = ds - 1 - sa;
                    /* (op, a on the left?) in a fixed order: add, sub(A - B), sub(B - A), mul */
                    for (int variant = 0; want >= 1 && want <= top && variant < 4 && J->count < J->cap_left; variant++) {
                        int op = variant == 0 ? OP_ADD : variant == 3 ? OP_MUL : OP_SUB;
                        int a_left = variant != 2;
                        int allowed = allowed_op[op];
                        /* A commutative pair is kept with its smaller side on the left (checked below), so a
                         * left side larger than any partner could be is never kept: skip the lookup. */
                        if (!allowed || ((op == OP_ADD || op == OP_MUL) && sa > want)) continue;
                        int ok = 1;
                        for (int i = 0; i < win_len && ok; i++) {
                            int64_t y = ys[rows[i]], x = A[rows[i]];
                            if (variant == 0) need[i] = y - x;
                            else if (variant == 1) need[i] = x - y;
                            else if (variant == 2) need[i] = y + x;
                            else if (x == 0 || y % x != 0) ok = 0;
                            else need[i] = y / x;
                        }
                        if (!ok) continue;
                        uint64_t h = 0x9E3779B97F4A7C15ULL;
                        for (int i = 0; i < win_len; i++) {
                            h ^= (uint64_t)need[i] * 0xff51afd7ed558ccdULL;
                            h = ((h << 31) | (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
                        }
                        h ^= h >> 29;
                        int64_t head = -1;
                        for (uint64_t i = h & (wsize - 1);; i = (i + 1) & (wsize - 1)) {
                            int32_t s = wslots[i];
                            if (!s) break;
                            int64_t hd = s - 1;
                            if (whash[hd] != h) continue;
                            int eq = 1;
                            for (int q = 0; q < win_len && eq; q++) eq = sigs[hd * n + rows[q]] == need[q];
                            if (eq) { head = hd; break; }
                        }
                        int steps = 0;
                        for (int64_t b = head; b >= 0 && steps < CHAIN_MAX && J->count < J->cap_left; b = wnext[b], steps++) {
                            if (sa + node_size[b] + 1 != ds) continue;
                            int64_t l = a_left ? a : b, r = a_left ? b : a;
                            if ((op == OP_ADD || op == OP_MUL) &&
                                (node_size[l] > node_size[r] || (node_size[l] == node_size[r] && l > r))) continue;
                            if (trivial(op, is_const[l], is_const[l] ? sigs[l * n] : 0, is_const[r],
                                        is_const[r] ? sigs[r * n] : 0, l == r)) continue;
                            int bad = verify(op, sigs + l * n, sigs + r * n, ys, n, tol);
                            if (bad <= tol && !mitm_push(J, op, l, r, bad, 0)) return;
                        }
                    }
                    int awant = ds - 3 - sa;
                    /* Affine: (A + B) + c, (A - B) + c, (B - A) + c with c != 0 fitted on the window. */
                    for (int variant = 0; affine && awant >= 1 && awant <= top && variant < 3 && J->count < J->cap_left; variant++) {
                        int op = variant == 0 ? OP_ADD : OP_SUB;
                        int a_left = variant != 2;
                        int allowed = allowed_op[op];
                        if (!allowed || (op == OP_ADD && sa > awant)) continue;
                        int ok = 1;
                        for (int i = 0; i < win_len && ok; i++) {
                            int64_t y = ys[rows[i]], x = A[rows[i]];
                            need[i] = variant == 0 ? y - x : variant == 1 ? x - y : y + x;
                            ok = need[i] >= -SAFE_ABS && need[i] <= SAFE_ABS;
                        }
                        if (!ok) continue;
                        uint64_t h = 0x9E3779B97F4A7C15ULL;
                        for (int i = 1; i < win_len; i++) {
                            h ^= (uint64_t)(need[i] - need[0]) * 0xff51afd7ed558ccdULL;
                            h = ((h << 31) | (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
                        }
                        h ^= h >> 29;
                        int64_t head = -1;
                        for (uint64_t i = h & (wsize - 1);; i = (i + 1) & (wsize - 1)) {
                            int32_t s = dslots[i];
                            if (!s) break;
                            int64_t hd = s - 1;
                            if (dhash[hd] != h) continue;
                            const int64_t *H = sigs + hd * n;
                            int eq = 1;
                            for (int q = 1; q < win_len && eq; q++) eq = H[rows[q]] - H[rows[0]] == need[q] - need[0];
                            if (eq) { head = hd; break; }
                        }
                        int steps = 0;
                        for (int64_t b = head; b >= 0 && steps < CHAIN_MAX && J->count < J->cap_left; b = dnext[b], steps++) {
                            if (sa + node_size[b] + 3 != ds) continue;
                            int64_t l = a_left ? a : b, r = a_left ? b : a;
                            if (op == OP_ADD &&
                                (node_size[l] > node_size[r] || (node_size[l] == node_size[r] && l > r))) continue;
                            if (trivial(op, is_const[l], is_const[l] ? sigs[l * n] : 0, is_const[r],
                                        is_const[r] ? sigs[r * n] : 0, l == r)) continue;
                            int64_t b0 = sigs[b * n + rows[0]];
                            int64_t c = variant == 1 ? b0 - need[0] : need[0] - b0;
                            if (c == 0) continue;
                            int bad = verify_affine(op, sigs + l * n, sigs + r * n, c, ys, n, tol);
                            if (bad <= tol && !mitm_push(J, op, l, r, bad, c)) return;
                        }
                    }
                    }
}

#if defined(GN_SEARCH_THREADS)
#include <pthread.h>
static void *mitm_thread(void *arg) {
    mitm_run((mitm_job *)arg);
    return NULL;
}
#endif

#define MITM_MAX_THREADS 16
#define MITM_MIN_PARALLEL 4096 /* fewer candidates: one thread does the whole window */
static int gn_search_threads = 1;

/* Worker threads for the meet in the middle (1 = none); returns the number in use. Results never depend on
 * it: each worker scans a contiguous range of candidates and the ranges are concatenated in order, up to
 * the same cap. Without GN_SEARCH_THREADS (no pthreads) it stays 1. */
int gn_search_set_threads(int n) {
#if defined(GN_SEARCH_THREADS)
    gn_search_threads = n < 1 ? 1 : n > MITM_MAX_THREADS ? MITM_MAX_THREADS : n;
#else
    (void)n;
    gn_search_threads = 1;
#endif
    return gn_search_threads;
}


/*
 * n            observations; ys[n] observed outputs
 * n_leaves     leaves (variables then constants), leaf_sigs[n_leaves * n], leaf_const[n_leaves] (0/1)
 * ops[n_ops]   operator codes in enumeration order
 * cap          arena capacity in nodes (>= n_leaves + 1); max_candidates is the candidate budget
 * node_*[cap]  out: node table (op = -1 for leaves; l/r = child node indices); sigs[cap * n] scratch arena
 * counts[max_size + 1], stats[4] = {evaluated, truncated, n_candidates, deepening ran}
 * match_*      out: nodes with <= tol mismatches, in enumeration order (capacity cap)
 * off_*        out: bias fits "node + r" (r != 0) with n - count(y - node == r) <= tol (capacity cap)
 * deepen_bad   deepen only if no match/offset has <= deepen_bad mismatches (-1: never)
 * deep_size    size of the deepened expressions; deep_max: iterative deepening up to this size (step 2)
 * win_rows[n_win * win_len] observation windows for the lookup
 * deep_*       out: kind -2 = bias (l + val), otherwise operator code with children l, r, plus val when
 *              val != 0 (affine: "(l op r) + val") (capacity cap)
 * Returns 0 on success, -1 on allocation failure.
 */
int gn_search(int n, const int64_t *ys, int n_leaves, const int64_t *leaf_sigs, const int32_t *leaf_const,
              int max_size, int keep_all_upto, int n_ops, const int32_t *ops, int64_t max_candidates,
              double max_seconds, int tol, int bias_max_size, int64_t cap,
              int32_t *node_op, int32_t *node_l, int32_t *node_r, int32_t *node_size, int64_t *sigs,
              int64_t *counts, int64_t *stats,
              int32_t *match_node, int32_t *match_bad, int64_t *n_match,
              int32_t *off_node, int32_t *off_bad, int64_t *off_val, int64_t *n_off,
              int deepen_bad, int deep_size, int deep_max, int n_win, int win_len, const int32_t *win_rows,
              int32_t *deep_kind, int32_t *deep_l, int32_t *deep_r, int32_t *deep_bad, int64_t *deep_val,
              int64_t *n_deep) {
    double t0 = now_s();
    int64_t evaluated = 0, ncand = 0;
    int truncated = 0;
    uint64_t tsize = 1;
    while (tsize < (uint64_t)cap * 2) tsize <<= 1;
    table_t tb;
    tb.slots = (int32_t *)calloc(tsize, sizeof(int32_t));
    tb.mask = tsize - 1;
    uint64_t *hashes = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)cap);
    int8_t *is_const = (int8_t *)calloc((size_t)cap, 1);
    int64_t lv_start[64], lv_end[64];
    if (!tb.slots || !hashes || !is_const || max_size >= 64 || n_leaves + 1 > cap) {
        free(tb.slots); free(hashes); free(is_const);
        return -1;
    }
    for (int s = 0; s <= max_size; s++) { lv_start[s] = lv_end[s] = 0; counts[s] = 0; }

    for (int k = 0; k < n_leaves; k++) {
        int64_t *row = sigs + ncand * n;
        memcpy(row, leaf_sigs + (int64_t)k * n, sizeof(int64_t) * (size_t)n);
        uint64_t h = hash_row(row, n);
        hashes[ncand] = h;
        if (!table_find(&tb, hashes, sigs, n, row, h)) table_insert(&tb, (int32_t)ncand, h);
        node_op[ncand] = -1; node_l[ncand] = k; node_r[ncand] = -1; node_size[ncand] = 1;
        is_const[ncand] = (int8_t)(leaf_const[k] != 0);
        ncand++;
    }
    counts[1] = n_leaves;
    lv_start[1] = 0; lv_end[1] = ncand;

    for (int size = 3; size <= max_size && !truncated; size += 2) {
        int64_t constructed = 0, start = ncand;
        for (int ls = 1; ls < size - 1 && !truncated; ls += 2) {
            int rs = size - 1 - ls;
            for (int pi = 0; pi < n_ops && !truncated; pi++) {
                int op = ops[pi];
                int comm = (op == OP_ADD || op == OP_MUL);
                if (comm && ls > rs) continue;
                if (op == OP_MOD && rs != 1) continue; /* divisor must be a constant leaf */
                for (int64_t i = lv_start[ls]; i < lv_end[ls] && !truncated; i++) {
                    int64_t j0 = (comm && ls == rs) ? lv_start[rs] + (i - lv_start[ls]) : lv_start[rs];
                    int a_const = is_const[i];
                    int64_t a_val = a_const ? sigs[i * n] : 0;
                    for (int64_t j = j0; j < lv_end[rs]; j++) {
                        int b_const = is_const[j];
                        int64_t b_val = b_const ? sigs[j * n] : 0;
                        if (trivial(op, a_const, a_val, b_const, b_val, i == j)) continue;
                        constructed++;
                        evaluated++;
                        int64_t *row = sigs + ncand * n;
                        if (!apply(op, sigs + i * n, sigs + j * n, n, row)) continue;
                        uint64_t h = hash_row(row, n);
                        int dup = table_find(&tb, hashes, sigs, n, row, h);
                        if (size > keep_all_upto && dup) continue;
                        hashes[ncand] = h;
                        if (!dup) table_insert(&tb, (int32_t)ncand, h);
                        node_op[ncand] = op; node_l[ncand] = (int32_t)i; node_r[ncand] = (int32_t)j;
                        node_size[ncand] = size;
                        ncand++;
                        if (ncand >= max_candidates || ncand >= cap ||
                            ((ncand & 255) == 0 && now_s() - t0 > max_seconds)) {
                            truncated = 1;
                            break;
                        }
                    }
                }
            }
        }
        counts[size] = constructed > 0 ? constructed : 1;
        lv_start[size] = start; lv_end[size] = ncand;
    }

    int64_t nm = 0, no = 0;
    for (int64_t k = 0; k < ncand; k++) {
        const int64_t *row = sigs + k * n;
        int bad = 0;
        for (int t = 0; t < n && bad <= tol; t++) bad += row[t] != ys[t];
        if (bad <= tol) { match_node[nm] = (int32_t)k; match_bad[nm] = bad; nm++; }
        if (n < 2 || is_const[k] || node_size[k] > bias_max_size) continue;
        /* Majority residual (Boyer-Moore): unique whenever it covers more than half of the observations. */
        int64_t cand = 0, votes = 0;
        if (tol == 0) {
            cand = ys[0] - row[0];
        } else {
            for (int t = 0; t < n; t++) {
                int64_t r = ys[t] - row[t];
                if (votes == 0) { cand = r; votes = 1; } else votes += (r == cand) ? 1 : -1;
            }
        }
        if (cand == 0) continue;
        int miss = 0;
        for (int t = 0; t < n && miss <= tol; t++) miss += (ys[t] - row[t]) != cand;
        if (miss <= tol) { off_node[no] = (int32_t)k; off_bad[no] = miss; off_val[no] = cand; no++; }
    }
    *n_match = nm;
    *n_off = no;
    stats[0] = evaluated; stats[1] = truncated; stats[2] = ncand; stats[3] = 0;
    *n_deep = 0;

    int best = n + 1;
    for (int64_t i = 0; i < nm; i++) if (match_bad[i] < best) best = match_bad[i];
    for (int64_t i = 0; i < no; i++) if (off_bad[i] < best) best = off_bad[i];
    int top = 1;
    for (int s = 1; s <= max_size; s += 2) if (lv_end[s] > lv_start[s]) top = s;
    int rc = 0;
    if (deepen_bad >= 0 && best > deepen_bad && deep_size > top && deep_size - 1 - top >= 1) {
        stats[3] = 1;
        /* A deeper rule is reported only when it explains more than every enumerated one: one that errs as often
         * as a shorter rule is less probable (Occam) and, on noisy series, came by the thousands. */
        if (best - 1 < tol) tol = best - 1;
        int64_t nd = 0;
        int has_mod = 0;
        for (int pi = 0; pi < n_ops; pi++) has_mod |= ops[pi] == OP_MOD;
        uint64_t wsize = 1;
        while (wsize < (uint64_t)ncand * 2 + 2) wsize <<= 1;
        /* Two window indexes: exact window outputs (for A op B) and outputs up to a shift (for A op B + c). */
        int32_t *wslots = (int32_t *)malloc(sizeof(int32_t) * wsize);
        int32_t *dslots = (int32_t *)malloc(sizeof(int32_t) * wsize);
        int32_t *wnext = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ncand + 1));
        int32_t *wtail = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ncand + 1));
        int32_t *dnext = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ncand + 1));
        int32_t *dtail = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ncand + 1));
        uint64_t *whash = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(ncand + 1));
        uint64_t *dhash = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(ncand + 1));
        int64_t *need = (int64_t *)malloc(sizeof(int64_t) * (size_t)(win_len + 1));
        /* Per constant leaf m > 1: observations a remainder by m can match, and how many it cannot. */
        int64_t n_lv1 = lv_end[1];
        int32_t *mod_idx = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n_lv1 * n + 1));
        int32_t *mod_nidx = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n_lv1 + 1));
        int32_t *mod_forced = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n_lv1 + 1));
        if (!wslots || !dslots || !wnext || !wtail || !dnext || !dtail || !whash || !dhash || !need || !mod_idx ||
            !mod_nidx || !mod_forced) rc = -1;
        for (int64_t c = 0; rc == 0 && c < n_lv1; c++) {
            mod_nidx[c] = 0; mod_forced[c] = 0;
            if (!is_const[c] || sigs[c * n] <= 1) continue;
            int64_t m = sigs[c * n];
            for (int t = 0; t < n; t++) {
                if (ys[t] >= 0 && ys[t] < m) mod_idx[c * n + mod_nidx[c]++] = t;
                else mod_forced[c]++;
            }
        }
        int allowed_op[4] = {0, 0, 0, 0}; /* indexed by OP_ADD, OP_SUB, OP_MUL, OP_MOD */
        for (int pi = 0; pi < n_ops; pi++) if (ops[pi] >= 0 && ops[pi] < 4) allowed_op[ops[pi]] = 1;
        int timed_out = 0;
        /* Iterative deepening: deep_size, deep_size + 2, ... deep_max, stopping at the first size that explains
         * all but deepen_bad observations. */
        for (int ds = deep_size; rc == 0 && ds <= deep_max && nd < cap && !timed_out; ds += 2) {
            int64_t nd0 = nd;
            int last = ds - 2; /* level whose bias / mod fits have ds nodes */
            /* 1. Bias fits on the level just below ds. */
            if (last <= max_size && n >= 2) {
                for (int64_t k = lv_start[last]; k < lv_end[last] && nd < cap; k++) {
                    const int64_t *row = sigs + k * n;
                    int64_t cand = 0, votes = 0;
                    for (int t = 0; t < n; t++) {
                        int64_t r = ys[t] - row[t];
                        if (votes == 0) { cand = r; votes = 1; } else votes += (r == cand) ? 1 : -1;
                    }
                    if (tol == 0) cand = ys[0] - row[0];
                    if (cand == 0) continue;
                    int miss = 0;
                    for (int t = 0; t < n && miss <= tol; t++) miss += (ys[t] - row[t]) != cand;
                    if (miss <= tol) { deep_kind[nd] = -2; deep_l[nd] = (int32_t)k; deep_r[nd] = -1;
                                       deep_bad[nd] = miss; deep_val[nd] = cand; nd++; }
                }
                /* 2. Remainders of that level by a constant leaf. */
                for (int64_t k = lv_start[last]; has_mod && k < lv_end[last] && nd < cap; k++) {
                    for (int64_t c = lv_start[1]; c < lv_end[1] && nd < cap; c++) {
                        if (!is_const[c] || sigs[c * n] <= 1) continue;
                        if (mod_forced[c] > tol) continue; /* too many outputs outside [0, m): never within tol */
                        int bad = verify_mod_const(sigs + k * n, sigs[c * n], mod_idx + c * n, mod_nidx[c],
                                                   mod_forced[c], ys, tol);
                        if (bad <= tol) { deep_kind[nd] = OP_MOD; deep_l[nd] = (int32_t)k; deep_r[nd] = (int32_t)c;
                                          deep_bad[nd] = bad; deep_val[nd] = 0; nd++; }
                    }
                }
            }
            /* When level ds - 2 is not enumerated, its bias fits come from an affine meet in the middle. */
            int affine = last > max_size;
            /* 3. Meet in the middle on each window: A op B (+ c) = y => B's window outputs follow from A's. */
            for (int w = 0; w < n_win && nd < cap && !timed_out; w++) {
                const int32_t *rows = win_rows + (int64_t)w * win_len;
                memset(wslots, 0, sizeof(int32_t) * wsize);
                if (affine) memset(dslots, 0, sizeof(int32_t) * wsize);
                for (int64_t k = 0; k < ncand; k++) {
                    const int64_t *S = sigs + k * n;
                    uint64_t h = 0x9E3779B97F4A7C15ULL;
                    for (int i = 0; i < win_len; i++) {
                        h ^= (uint64_t)S[rows[i]] * 0xff51afd7ed558ccdULL;
                        h = ((h << 31) | (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
                    }
                    h ^= h >> 29;
                    whash[k] = h;
                    wnext[k] = -1;
                    for (uint64_t i = h & (wsize - 1);; i = (i + 1) & (wsize - 1)) {
                        int32_t s = wslots[i];
                        if (!s) { wslots[i] = (int32_t)k + 1; wtail[k] = (int32_t)k; break; }
                        int64_t hd = s - 1;
                        if (whash[hd] != h) continue;
                        int eq = 1;
                        for (int q = 0; q < win_len && eq; q++) eq = sigs[hd * n + rows[q]] == S[rows[q]];
                        if (eq) { wnext[wtail[hd]] = (int32_t)k; wtail[hd] = (int32_t)k; break; }
                    }
                    if (!affine) continue;
                    h = 0x9E3779B97F4A7C15ULL;
                    for (int i = 1; i < win_len; i++) {
                        h ^= (uint64_t)(S[rows[i]] - S[rows[0]]) * 0xff51afd7ed558ccdULL;
                        h = ((h << 31) | (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
                    }
                    h ^= h >> 29;
                    dhash[k] = h;
                    dnext[k] = -1;
                    for (uint64_t i = h & (wsize - 1);; i = (i + 1) & (wsize - 1)) {
                        int32_t s = dslots[i];
                        if (!s) { dslots[i] = (int32_t)k + 1; dtail[k] = (int32_t)k; break; }
                        int64_t hd = s - 1;
                        if (dhash[hd] != h) continue;
                        const int64_t *H = sigs + hd * n;
                        int eq = 1;
                        for (int q = 1; q < win_len && eq; q++)
                            eq = H[rows[q]] - H[rows[0]] == S[rows[q]] - S[rows[0]];
                        if (eq) { dnext[dtail[hd]] = (int32_t)k; dtail[hd] = (int32_t)k; break; }
                    }
                }
                {
                    mitm_ctx C = {sigs, ys, n, win_len, ds, top, affine, tol, rows, node_size, wslots, wnext,
                                  dslots, dnext, is_const, whash, dhash, wsize, allowed_op, t0, max_seconds};
                    int nt = ncand < MITM_MIN_PARALLEL ? 1 : gn_search_threads;
                    if (nt <= 1) {
                        mitm_job J = {&C, 0, ncand, cap - nd, 0, cap - nd, deep_kind + nd, deep_l + nd, deep_r + nd,
                                      deep_bad + nd, deep_val + nd, need, 0, 0, 0};
                        mitm_run(&J);
                        nd += J.count;
                        if (J.timed_out) { stats[1] = 1; timed_out = 1; }
                    }
#if defined(GN_SEARCH_THREADS)
                    else {
                        mitm_job jobs[MITM_MAX_THREADS];
                        pthread_t tid[MITM_MAX_THREADS];
                        int started[MITM_MAX_THREADS];
                        int64_t chunk = (ncand + nt - 1) / nt;
                        for (int i = 0; i < nt; i++) {
                            int64_t a0 = (int64_t)i * chunk, a1 = a0 + chunk > ncand ? ncand : a0 + chunk;
                            mitm_job J = {&C, a0, a1, cap - nd, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                          (int64_t *)malloc(sizeof(int64_t) * (size_t)(win_len + 1)), 0, 0, 1};
                            if (!J.need) J.failed = 1;
                            jobs[i] = J;
                        }
                        for (int i = 0; i < nt; i++)
                            started[i] = !jobs[i].failed && pthread_create(&tid[i], NULL, mitm_thread, &jobs[i]) == 0;
                        for (int i = 0; i < nt; i++) {
                            if (started[i]) pthread_join(tid[i], NULL);
                            else if (!jobs[i].failed) mitm_run(&jobs[i]); /* no thread: run it on this one */
                        }
                        for (int i = 0; i < nt; i++) {
                            if (jobs[i].failed) rc = -1;
                            if (jobs[i].timed_out) { stats[1] = 1; timed_out = 1; }
                            for (int64_t q = 0; q < jobs[i].count && nd < cap; q++) {
                                deep_kind[nd] = jobs[i].kind[q]; deep_l[nd] = jobs[i].l[q];
                                deep_r[nd] = jobs[i].r[q]; deep_bad[nd] = jobs[i].bad[q];
                                deep_val[nd] = jobs[i].val[q]; nd++;
                            }
                            free(jobs[i].kind); free(jobs[i].l); free(jobs[i].r); free(jobs[i].bad);
                            free(jobs[i].val); free(jobs[i].need);
                        }
                    }
#endif
                }
            }
            int good = 0;
            for (int64_t k = nd0; k < nd && !good; k++) good = deep_bad[k] <= deepen_bad;
            if (good) break;
        }
        free(wslots); free(dslots); free(wnext); free(wtail); free(dnext); free(dtail); free(whash); free(dhash);
        free(need); free(mod_idx); free(mod_nidx); free(mod_forced);
        *n_deep = nd;
    }
    free(tb.slots); free(hashes); free(is_const);
    return rc;
}

/* Procedural memory (genesis.induction._library_search): instantiate one remembered shape over every
 * assignment of the variables to its V slots and of the constants to its C slots, in itertools.product order
 * (V slots first, the last slot varying fastest). prog is the shape in post-order: a token >= 0 is a binary
 * operator, -1 the next V slot, -2 the next C slot. With fit_bias the shape is "add(X, C)" and prog is X: the
 * top-level constant is the majority residual y - X (unique because 2 * tol < n, so it is also the most
 * common residual), and an instance where X is undefined on some observation is skipped and not counted;
 * otherwise an undefined output is a mismatch. Instances with at most tol mismatches are reported with their
 * assignment index, their mismatch count and the fitted constant. Returns -1 on bad arguments. */
#define PROG_MAX 31
int gn_shapes(int n, const int64_t *ys, int n_vars, const int64_t *var_sigs, int n_consts,
              const int64_t *const_vals, int prog_len, const int32_t *prog, int n_vslots, int n_cslots,
              int fit_bias, int tol, int64_t total, int64_t *hit_idx, int32_t *hit_bad, int64_t *hit_r,
              int64_t *n_hits, int64_t *evaluated) {
    *n_hits = 0;
    *evaluated = 0;
    if (n <= 0 || prog_len <= 0 || prog_len > PROG_MAX || n_vslots < 0 || n_cslots < 0 ||
        n_vslots + n_cslots > PROG_MAX || (n_vslots && n_vars <= 0) || (n_cslots && n_consts <= 0) ||
        (fit_bias && 2 * tol >= n))
        return -1;
    int depth = 0, nv = 0, nc = 0;
    for (int k = 0; k < prog_len; k++) {
        int32_t tok = prog[k];
        if (tok == -1) { nv++; depth++; }
        else if (tok == -2) { nc++; depth++; }
        else if (tok >= OP_ADD && tok <= OP_MOD && depth >= 2) depth--;
        else return -1;
    }
    if (depth != 1 || nv != n_vslots || nc != n_cslots) return -1;
    int32_t vsel[PROG_MAX], csel[PROG_MAX];
    int64_t st[PROG_MAX + 1];
    int64_t *vals = fit_bias ? malloc(sizeof(int64_t) * (size_t)n) : NULL;
    if (fit_bias && !vals) return -1;
    for (int64_t idx = 0; idx < total; idx++) {
        int64_t rem = idx;
        for (int k = n_cslots - 1; k >= 0; k--) { csel[k] = (int32_t)(rem % n_consts); rem /= n_consts; }
        for (int k = n_vslots - 1; k >= 0; k--) { vsel[k] = (int32_t)(rem % n_vars); rem /= n_vars; }
        int bad = 0, skip = 0;
        for (int t = 0; t < n; t++) {
            int sp = 0, vi = 0, ci = 0, ok = 1;
            for (int k = 0; k < prog_len && ok; k++) {
                int32_t tok = prog[k];
                if (tok == -1) st[sp++] = var_sigs[(int64_t)vsel[vi++] * n + t];
                else if (tok == -2) st[sp++] = const_vals[csel[ci++]];
                else { sp--; ok = combine(tok, st[sp - 1], st[sp], &st[sp - 1]); }
            }
            if (fit_bias) {
                if (!ok) { skip = 1; break; }
                vals[t] = st[0];
            } else if (!ok || st[0] != ys[t]) {
                if (++bad > tol) break;
            }
        }
        if (skip) continue;
        ++*evaluated;
        int64_t r = 0;
        if (fit_bias) {
            /* Boyer-Moore majority of the residuals, then its exact mismatch count. */
            int64_t cnt = 0;
            for (int t = 0; t < n; t++) {
                int64_t res = ys[t] - vals[t];
                if (cnt == 0) { r = res; cnt = 1; }
                else cnt += res == r ? 1 : -1;
            }
            for (int t = 0; t < n && bad <= tol; t++)
                if (ys[t] - vals[t] != r || ys[t] < -LIMIT || ys[t] > LIMIT) bad++;
        }
        if (bad <= tol) {
            hit_idx[*n_hits] = idx;
            hit_bad[*n_hits] = bad;
            hit_r[*n_hits] = r;
            ++*n_hits;
        }
    }
    free(vals);
    return 0;
}

/* Exact sparse linear induction (genesis.linear holds the pure-Python reference, linear_rules): for every window
 * rank w, every feature subset s (in order) and every row combination of that rank not tried before for a subset
 * of the same size (combo_off / combo_cnt per (k, w), k = |s| + 1 unknowns), the k x (k + 1) system
 * [features of s, 1 | y] is solved; a solution with integer, non-zero coefficients of magnitude <= max_coef and a
 * constant of magnitude <= max_const is scored on all observations (at most tol mismatches, at least
 * k + min_support matches) and reported once, in discovery order, up to cap.
 * The reference eliminates over the integers (Bareiss), whose intermediate values outgrow any fixed width on long
 * series; the kernel reaches the same decisions modulo 31-bit primes and proves each one exactly:
 *   - non-singular modulo a prime implies det != 0: the solution is unique, and when it is an admissible integer
 *     vector it equals the symmetric residues of the modular solution (all bounds are below p / 2); so the
 *     residues are bounds-checked, then substituted into the k equations exactly: they hold iff the reference
 *     accepts;
 *   - singular modulo primes whose product exceeds Hadamard's bound on |det| implies det == 0: the reference
 *     finds the system singular too.
 * A system the kernel cannot settle that way (a value flagged in big, an overflow without 128-bit integers, a
 * bound beyond the primes) is left to the caller: the kernel stores its position in pos and returns 3, and is
 * called again after it. The loop starts at pos = (w, s, combination) with n_out results and solved systems
 * already counted. Returns 0 when done, -1 on bad arguments. */
#define LIN_MAXK 9
#define LIN_NP 12
static const int64_t LIN_PRIMES[LIN_NP] = {2147483647LL, 2147483629LL, 2147483587LL, 2147483579LL, 2147483563LL,
                                           2147483549LL, 2147483543LL, 2147483497LL, 2147483489LL, 2147483477LL,
                                           2147483423LL, 2147483399LL};
static int lin_mul(int64_t a, int64_t b, int64_t *r) {
    if (a == 0 || b == 0) { *r = 0; return 0; }
    if (a == INT64_MIN || b == INT64_MIN) return 1;
    int64_t aa = a < 0 ? -a : a, bb = b < 0 ? -b : b;
    if (aa > INT64_MAX / bb) return 1;
    *r = a * b;
    return 0;
}

static int lin_add(int64_t a, int64_t b, int64_t *r) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 1;
    *r = a + b;
    return 0;
}

/* acc += x * v exactly (1 on overflow, impossible with 128-bit integers: |x| <= 2^30, |v| <= 2^62, <= 9 terms). */
#ifdef __SIZEOF_INT128__
typedef __int128 lin_acc_t;
static int lin_fma(lin_acc_t *acc, int64_t x, int64_t v) { *acc += (lin_acc_t)x * v; return 0; }
#else
typedef int64_t lin_acc_t;
static int lin_fma(lin_acc_t *acc, int64_t x, int64_t v) { int64_t t; return lin_mul(x, v, &t) || lin_add(*acc, t, acc); }
#endif

static int64_t lin_inv(int64_t a, int64_t p) { /* a in [1, p): extended Euclid */
    int64_t r0 = p, r1 = a, t0 = 0, t1 = 1;
    while (r1) {
        int64_t q = r0 / r1, r = r0 - q * r1, t = t0 - q * t1;
        r0 = r1; r1 = r; t0 = t1; t1 = t;
    }
    return t0 < 0 ? t0 + p : t0;
}

/* Gauss-Jordan elimination of the k x (k + 1) system modulo p into mm; 1 if non-singular modulo p. */
static int lin_gj(int64_t m[][LIN_MAXK + 1], int k, int64_t p, int64_t mm[][LIN_MAXK + 1]) {
    for (int i = 0; i < k; i++)
        for (int j = 0; j <= k; j++) mm[i][j] = ((m[i][j] % p) + p) % p;
    for (int c = 0; c < k; c++) {
        if (mm[c][c] == 0) {
            int i = c + 1;
            while (i < k && mm[i][c] == 0) i++;
            if (i == k) return 0;
            for (int j = 0; j <= k; j++) { int64_t t = mm[c][j]; mm[c][j] = mm[i][j]; mm[i][j] = t; }
        }
        int64_t inv = lin_inv(mm[c][c], p);
        for (int i = 0; i < k; i++) {
            if (i == c || mm[i][c] == 0) continue;
            int64_t f = mm[i][c] * inv % p;
            for (int j = c; j <= k; j++) mm[i][j] = ((mm[i][j] - f * mm[c][j]) % p + p) % p;
        }
    }
    return 1;
}

int gn_linear(int n, const int64_t *ys, int n_feats, const int64_t *cols, const int8_t *big, int n_subsets,
              const int32_t *sub_len, const int32_t *sub_feat, int max_terms, int n_windows, const int32_t *combo_off,
              const int32_t *combo_cnt, const int32_t *combos, int tol, int64_t max_coef, int64_t max_const,
              int min_support, int cap, int32_t *out_sub, int64_t *out_coef, int64_t *out_c, int32_t *out_bad,
              int32_t *n_out, int64_t *solved, int32_t *pos) {
    if (n <= 0 || n_feats < 0 || max_terms < 1 || max_terms + 1 > LIN_MAXK || cap <= 0 || *n_out >= cap)
        return -1;
    int64_t m[LIN_MAXK][LIN_MAXK + 1], coef[LIN_MAXK];
    const int8_t *big_y = big + (int64_t)n_feats * n;
    for (int w = pos[0]; w < n_windows; w++) {
        for (int s = w == pos[0] ? pos[1] : 0; s < n_subsets; s++) {
            int nf = sub_len[s], k = nf + 1;
            if (nf < 1 || nf > max_terms) return -1;
            const int32_t *fs = sub_feat + (int64_t)s * max_terms;
            int slot = k * n_windows + w;
            int c0 = w == pos[0] && s == pos[1] ? pos[2] : 0;
            const int32_t *rows = combos + combo_off[slot] + (int64_t)c0 * k;
            for (int ci = c0; ci < combo_cnt[slot]; ci++, rows += k) {
                pos[0] = w; pos[1] = s; pos[2] = ci;
                for (int i = 0; i < k; i++) {
                    int r = rows[i];
                    if (big_y[r]) return 3;
                    for (int j = 0; j < nf; j++) {
                        if (big[(int64_t)fs[j] * n + r]) return 3;
                        m[i][j] = cols[(int64_t)fs[j] * n + r];
                    }
                    m[i][nf] = 1;
                    m[i][k] = ys[r];
                }
                /* Hadamard: det^2 <= prod of the squared row norms (in double, with a margin of 4). */
                double h2 = 4.0, m2 = 1.0;
                for (int i = 0; i < k; i++) {
                    double ss = 0;
                    for (int j = 0; j < k; j++) ss += (double)m[i][j] * (double)m[i][j];
                    h2 *= ss * (1 + 1e-9);
                }
                int64_t mm[LIN_MAXK][LIN_MAXK + 1], pr = 0;
                int state = 0; /* 1 non-singular modulo pr, 2 singular over the integers */
                for (int q = 0; q < LIN_NP && !state; q++) {
                    if (lin_gj(m, k, LIN_PRIMES[q], mm)) { state = 1; pr = LIN_PRIMES[q]; }
                    else if ((m2 *= (double)LIN_PRIMES[q] * (double)LIN_PRIMES[q]) > h2) state = 2;
                }
                if (!state) return 3;
                ++*solved;
                if (state == 2) continue;
                int ok = 1;
                for (int i = 0; i < k; i++) {
                    coef[i] = mm[i][k] * lin_inv(mm[i][i], pr) % pr;
                    if (coef[i] > pr / 2) coef[i] -= pr;
                }
                int64_t c = coef[k - 1];
                for (int i = 0; i < nf && ok; i++)
                    if (coef[i] == 0 || coef[i] > max_coef || coef[i] < -max_coef) ok = 0;
                if (!ok || c > max_const || c < -max_const) continue;
                int holds = 1;
                for (int i = 0; i < k && holds; i++) {
                    lin_acc_t v = 0;
                    for (int j = 0; j < k; j++)
                        if (lin_fma(&v, coef[j], m[i][j])) { --*solved; return 3; }
                    holds = v == (lin_acc_t)m[i][k];
                }
                if (!holds) continue;
                int dup = 0;
                for (int o = 0; o < *n_out && !dup; o++) {
                    if (out_sub[o] != s || out_c[o] != c) continue;
                    dup = 1;
                    for (int i = 0; i < nf; i++)
                        if (out_coef[(int64_t)o * max_terms + i] != coef[i]) { dup = 0; break; }
                }
                if (dup) continue;
                int bad = 0;
                for (int r = 0; r < n; r++) {
                    lin_acc_t v = c;
                    if (big_y[r]) { --*solved; return 3; }
                    for (int j = 0; j < nf; j++) {
                        if (big[(int64_t)fs[j] * n + r] || lin_fma(&v, coef[j], cols[(int64_t)fs[j] * n + r])) {
                            --*solved;
                            return 3;
                        }
                    }
                    if (v != (lin_acc_t)ys[r] && ++bad > tol) break;
                }
                if (bad <= tol && n - bad >= k + min_support) {
                    out_sub[*n_out] = s;
                    for (int i = 0; i < nf; i++) out_coef[(int64_t)*n_out * max_terms + i] = coef[i];
                    out_c[*n_out] = c;
                    out_bad[*n_out] = bad;
                    if (++*n_out >= cap) return 0;
                }
            }
        }
    }
    return 0;
}
