/* Breadth-first search over chains of grid operations, for genesis.grid_search.
 *
 * A state is the list of grids that one chain of operations gives for every example input and every test input.
 * Level k holds the distinct states reachable with k operations; a state whose example grids equal the expected
 * outputs (exactly, or up to one consistent recolouring) is a solution. The search only proposes programs: Python
 * runs every proposed program again with its own operations and keeps it only if it reproduces every example.
 * The operations mirror those of genesis/grids.py; see OPS in genesis/grid_search.py for their names.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXD 30
#define MAXN 16          /* grids per state: examples + tests */
#define MAXLEN 6         /* operations per program */

typedef struct { int h, w; unsigned char c[MAXD * MAXD]; } Grid;

static double now(void) {  /* processor time: portable C99, and the search runs on one thread */
    return (double)clock() / CLOCKS_PER_SEC;
}

/* Same rule as grids.background: black if it covers a third of the grid, else the most frequent colour, ties to
 * the colour met first in reading order. */
static int background(const Grid *g) {
    int count[10] = {0}, first[10];
    int n = g->h * g->w;
    for (int k = 0; k < 10; k++) first[k] = n;
    for (int k = 0; k < n; k++) {
        int v = g->c[k];
        if (count[v]++ == 0) first[v] = k;
    }
    if (n == 0 || count[0] * 3 >= n) return 0;
    int best = -1;
    for (int v = 0; v < 10; v++)
        if (count[v] && (best < 0 || count[v] > count[best] || (count[v] == count[best] && first[v] < first[best])))
            best = v;
    return best;
}

#define AT(g, i, j) ((g)->c[(i) * (g)->w + (j)])

static int rot90(const Grid *g, Grid *o) {  /* clockwise, as grids._rot */
    o->h = g->w; o->w = g->h;
    for (int i = 0; i < o->h; i++)
        for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, g->h - 1 - j, i);
    return 1;
}

static int sym(const Grid *g, Grid *o, int kind) {
    Grid t;
    switch (kind) {
    case 0: return rot90(g, o);
    case 1: rot90(g, &t); return rot90(&t, o);
    case 2: rot90(g, &t); rot90(&t, o); t = *o; return rot90(&t, o);
    case 3: o->h = g->h; o->w = g->w;
        for (int i = 0; i < g->h; i++) for (int j = 0; j < g->w; j++) AT(o, i, j) = AT(g, i, g->w - 1 - j);
        return 1;
    case 4: o->h = g->h; o->w = g->w;
        for (int i = 0; i < g->h; i++) for (int j = 0; j < g->w; j++) AT(o, i, j) = AT(g, g->h - 1 - i, j);
        return 1;
    case 5: o->h = g->w; o->w = g->h;
        for (int i = 0; i < o->h; i++) for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, j, i);
        return 1;
    case 6: o->h = g->w; o->w = g->h;   /* anti-transpose */
        for (int i = 0; i < o->h; i++)
            for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, g->h - 1 - j, g->w - 1 - i);
        return 1;
    }
    return 0;
}

static int crop(const Grid *g, Grid *o) {
    int bg = background(g), i0 = MAXD, i1 = -1, j0 = MAXD, j1 = -1;
    for (int i = 0; i < g->h; i++)
        for (int j = 0; j < g->w; j++)
            if (AT(g, i, j) != bg) {
                if (i < i0) i0 = i;
                if (i > i1) i1 = i;
                if (j < j0) j0 = j;
                if (j > j1) j1 = j;
            }
    if (i1 < 0) return 0;
    o->h = i1 - i0 + 1; o->w = j1 - j0 + 1;
    for (int i = 0; i < o->h; i++) for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, i0 + i, j0 + j);
    return 1;
}

static void gravity_down(const Grid *g, Grid *o, int bg) {
    o->h = g->h; o->w = g->w;
    for (int j = 0; j < g->w; j++) {
        int k = g->h - 1;
        for (int i = g->h - 1; i >= 0; i--)
            if (AT(g, i, j) != bg) AT(o, k--, j) = AT(g, i, j);
        while (k >= 0) AT(o, k--, j) = bg;
    }
}

static int gravity(const Grid *g, Grid *o, int dir) {  /* 0 down, 1 left, 2 up, 3 right, as grids.gravity */
    int bg = background(g);
    Grid t = *g, u;
    for (int k = 0; k < dir; k++) { rot90(&t, &u); t = u; }
    gravity_down(&t, &u, bg);
    t = u;
    for (int k = 0; k < (4 - dir) % 4; k++) { rot90(&t, &u); t = u; }
    *o = t;
    return 1;
}

static int only_colour(const Grid *g, Grid *o, int colour, int keep) {
    int bg = background(g);
    *o = *g;
    for (int k = 0; k < g->h * g->w; k++) if ((g->c[k] == colour) != keep) o->c[k] = bg;
    return 1;
}

static int upscale(const Grid *g, Grid *o, int f) {
    if (g->h * f > MAXD || g->w * f > MAXD) return 0;
    o->h = g->h * f; o->w = g->w * f;
    for (int i = 0; i < o->h; i++) for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, i / f, j / f);
    return 1;
}

static int part(const Grid *g, Grid *o, int which) {
    int hh = (g->h + 1) / 2, hw = (g->w + 1) / 2, r0 = 0, c0 = 0;
    o->h = g->h; o->w = g->w;
    switch (which) {
    case 0: if (g->h < 2) return 0; o->h = hh; break;
    case 1: if (g->h < 2) return 0; o->h = hh; r0 = g->h - hh; break;
    case 2: if (g->w < 2) return 0; o->w = hw; break;
    case 3: if (g->w < 2) return 0; o->w = hw; c0 = g->w - hw; break;
    case 4: if (g->h < 2 || g->w < 2) return 0; o->h = hh; o->w = hw; break;
    default: return 0;
    }
    for (int i = 0; i < o->h; i++) for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, r0 + i, c0 + j);
    return 1;
}

static int dedupe(const Grid *g, Grid *o) {
    Grid t;
    t.w = g->w; t.h = 0;
    for (int i = 0; i < g->h; i++)
        if (i == 0 || memcmp(&AT(g, i, 0), &AT(g, i - 1, 0), g->w)) {
            memcpy(&t.c[t.h * t.w], &AT(g, i, 0), g->w);
            t.h++;
        }
    o->h = t.h; o->w = 0;
    for (int j = 0; j < t.w; j++) {
        int same = j > 0;
        for (int i = 0; same && i < t.h; i++) if (AT(&t, i, j) != AT(&t, i, j - 1)) same = 0;
        if (same) continue;
        for (int i = 0; i < t.h; i++) o->c[i * MAXD + o->w] = AT(&t, i, j);
        o->w++;
    }
    for (int i = 0; i < o->h; i++) memmove(&o->c[i * o->w], &o->c[i * MAXD], o->w);
    return 1;
}

static int mirror(const Grid *g, Grid *o, int below) {
    if (below ? g->h * 2 > MAXD : g->w * 2 > MAXD) return 0;
    Grid f;
    sym(g, &f, below ? 4 : 3);
    if (below) {
        o->h = g->h * 2; o->w = g->w;
        memcpy(o->c, g->c, g->h * g->w);
        memcpy(o->c + g->h * g->w, f.c, g->h * g->w);
    } else {
        o->h = g->h; o->w = g->w * 2;
        for (int i = 0; i < g->h; i++)
            for (int j = 0; j < g->w; j++) { AT(o, i, j) = AT(g, i, j); AT(o, i, g->w + j) = AT(&f, i, j); }
    }
    return 1;
}

/* Objects: 8-connected non-background cells of any colour, found in reading order as grids.objects does. */
static int components(const Grid *g, int bg, int *label, int *sizes) {
    int n = 0, stack[MAXD * MAXD];
    for (int k = 0; k < g->h * g->w; k++) label[k] = -1;
    for (int k = 0; k < g->h * g->w; k++) {
        if (g->c[k] == bg || label[k] >= 0) continue;
        int top = 0;
        stack[top++] = k; label[k] = n; sizes[n] = 0;
        while (top) {
            int p = stack[--top], a = p / g->w, b = p % g->w;
            sizes[n]++;
            for (int da = -1; da <= 1; da++)
                for (int db = -1; db <= 1; db++) {
                    int x = a + da, y = b + db;
                    if ((da || db) && x >= 0 && x < g->h && y >= 0 && y < g->w) {
                        int q = x * g->w + y;
                        if (g->c[q] != bg && label[q] < 0) { label[q] = n; stack[top++] = q; }
                    }
                }
        }
        n++;
    }
    return n;
}

static int keep_largest(const Grid *g, Grid *o) {
    int bg = background(g), label[MAXD * MAXD], sizes[MAXD * MAXD];
    int n = components(g, bg, label, sizes);
    if (n < 2) return 0;
    int best = 0;
    for (int k = 1; k < n; k++) if (sizes[k] > sizes[best]) best = k;
    *o = *g;
    for (int k = 0; k < g->h * g->w; k++) if (label[k] != best) o->c[k] = bg;
    return 1;
}

static int largest_box(const Grid *g, Grid *o) {
    int bg = background(g), label[MAXD * MAXD], sizes[MAXD * MAXD];
    int n = components(g, bg, label, sizes);
    if (n == 0) return 0;
    int best = 0, second = -1;
    for (int k = 1; k < n; k++) if (sizes[k] > sizes[best]) best = k;
    for (int k = 0; k < n; k++) if (k != best && (second < 0 || sizes[k] > sizes[second])) second = k;
    if (second >= 0 && sizes[second] == sizes[best]) return 0;
    int i0 = MAXD, i1 = -1, j0 = MAXD, j1 = -1;
    for (int k = 0; k < g->h * g->w; k++)
        if (label[k] == best) {
            int i = k / g->w, j = k % g->w;
            if (i < i0) i0 = i;
            if (i > i1) i1 = i;
            if (j < j0) j0 = j;
            if (j > j1) j1 = j;
        }
    o->h = i1 - i0 + 1; o->w = j1 - j0 + 1;
    for (int i = 0; i < o->h; i++) for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, i0 + i, j0 + j);
    return 1;
}

static int hollow(const Grid *g, Grid *o) {
    int bg = background(g);
    *o = *g;
    for (int i = 1; i < g->h - 1; i++)
        for (int j = 1; j < g->w - 1; j++) {
            int c = AT(g, i, j);
            if (c != bg && AT(g, i - 1, j) == c && AT(g, i + 1, j) == c && AT(g, i, j - 1) == c && AT(g, i, j + 1) == c)
                AT(o, i, j) = bg;
        }
    return 1;
}

static int fill_holes(const Grid *g, Grid *o, int colour) {
    int bg = background(g), stack[MAXD * MAXD], top = 0;
    unsigned char reach[MAXD * MAXD];
    memset(reach, 0, sizeof reach);
    for (int i = 0; i < g->h; i++)
        for (int j = 0; j < g->w; j++)
            if ((i == 0 || j == 0 || i == g->h - 1 || j == g->w - 1) && AT(g, i, j) == bg) {
                reach[i * g->w + j] = 1; stack[top++] = i * g->w + j;
            }
    while (top) {
        int p = stack[--top], a = p / g->w, b = p % g->w;
        int nb[4][2] = {{a + 1, b}, {a - 1, b}, {a, b + 1}, {a, b - 1}};
        for (int k = 0; k < 4; k++) {
            int x = nb[k][0], y = nb[k][1];
            if (x >= 0 && x < g->h && y >= 0 && y < g->w && AT(g, x, y) == bg && !reach[x * g->w + y]) {
                reach[x * g->w + y] = 1; stack[top++] = x * g->w + y;
            }
        }
    }
    *o = *g;
    for (int k = 0; k < g->h * g->w; k++) if (g->c[k] == bg && !reach[k]) o->c[k] = colour;
    return 1;
}

static int tile(const Grid *g, Grid *o, int kind) {
    int n = kind == 1 || kind == 2 ? 2 : 1, m = kind == 0 || kind == 2 ? 2 : 1;
    if (g->h * n > MAXD || g->w * m > MAXD) return 0;
    o->h = g->h * n; o->w = g->w * m;
    for (int i = 0; i < o->h; i++) for (int j = 0; j < o->w; j++) AT(o, i, j) = AT(g, i % g->h, j % g->w);
    return 1;
}

static int symmetrize(const Grid *g, Grid *o, int mode) {  /* 0 h, 1 v, 2 both, as grids.symmetrize */
    int bg = background(g), h = g->h, w = g->w;
    *o = *g;
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            if (AT(o, i, j) != bg) continue;
            int xs[3], ys[3], k = 0;
            if (mode == 0 || mode == 2) { xs[k] = i; ys[k++] = w - 1 - j; }
            if (mode == 1 || mode == 2) { xs[k] = h - 1 - i; ys[k++] = j; }
            if (mode == 2) { xs[k] = h - 1 - i; ys[k++] = w - 1 - j; }
            for (int a = 0; a < k; a++)
                if (AT(g, xs[a], ys[a]) != bg) { AT(o, i, j) = AT(g, xs[a], ys[a]); break; }
        }
    return 1;
}

static int apply(int op, int p, const Grid *g, Grid *o) {
    switch (op) {
    case 0: return sym(g, o, p);
    case 1: return crop(g, o);
    case 2: return gravity(g, o, p);
    case 3: return only_colour(g, o, p, 1);
    case 4: return only_colour(g, o, p, 0);
    case 5: return upscale(g, o, p);
    case 6: return part(g, o, p);
    case 7: return dedupe(g, o);
    case 8: return mirror(g, o, p);
    case 9: return keep_largest(g, o);
    case 10: return hollow(g, o);
    case 11: return fill_holes(g, o, p);
    case 12: return largest_box(g, o);
    case 13: return tile(g, o, p);
    case 14: return symmetrize(g, o, p);
    }
    return 0;
}

/* ------------------------------------------------------------------ the search */
typedef struct { int parent, op; uint64_t hash; long off; } Node;

static uint64_t hash_grids(const Grid *gs, int n) {
    uint64_t h = 1469598103934665603ULL;
    for (int k = 0; k < n; k++) {
        h = (h ^ (uint64_t)(gs[k].h * 64 + gs[k].w)) * 1099511628211ULL;
        for (int q = 0; q < gs[k].h * gs[k].w; q++) h = (h ^ gs[k].c[q]) * 1099511628211ULL;
    }
    return h ? h : 1;
}

static int seen_add(uint64_t *table, long cap, uint64_t h) {  /* 1 if new */
    long k = (long)(h % (uint64_t)cap);
    while (table[k]) {
        if (table[k] == h) return 0;
        k = (k + 1) % cap;
    }
    table[k] = h;
    return 1;
}

static int goal(const Grid *gs, int n_train, const Grid *want) {  /* 2 exact, 1 up to a recolouring, 0 no */
    int map[10], exact = 1;
    for (int k = 0; k < 10; k++) map[k] = -1;
    for (int t = 0; t < n_train; t++) {
        if (gs[t].h != want[t].h || gs[t].w != want[t].w) return 0;
        for (int q = 0; q < gs[t].h * gs[t].w; q++) {
            int a = gs[t].c[q], b = want[t].c[q];
            if (a != b) exact = 0;
            if (map[a] < 0) map[a] = b;
            else if (map[a] != b) return 0;
        }
    }
    return exact ? 2 : 1;
}

static void pack(const Grid *gs, int n, unsigned char *dst) {
    for (int k = 0; k < n; k++) {
        *dst++ = (unsigned char)gs[k].h; *dst++ = (unsigned char)gs[k].w;
        memcpy(dst, gs[k].c, gs[k].h * gs[k].w); dst += gs[k].h * gs[k].w;
    }
}

static void unpack(const unsigned char *src, int n, Grid *gs) {
    for (int k = 0; k < n; k++) {
        gs[k].h = *src++; gs[k].w = *src++;
        memcpy(gs[k].c, src, gs[k].h * gs[k].w); src += gs[k].h * gs[k].w;
    }
}

static long packed_size(const Grid *gs, int n) {
    long s = 0;
    for (int k = 0; k < n; k++) s += 2 + gs[k].h * gs[k].w;
    return s;
}

/* Inputs: n grids (examples first, then tests) and n_train expected outputs, as (h, w, cells) concatenated.
 * ops: n_ops pairs (op, parameter). Output: up to max_out programs of found_len[k] operations (indices into ops)
 * in found_ops[k * MAXLEN ...], found_exact[k] 1 if exact. Returns the number of programs found. */
int gs_search(int n, int n_train, const unsigned char *grids, const unsigned char *wanted, int n_ops,
              const int *ops, int max_depth, double max_seconds, long max_states, long arena_bytes, int max_out,
              int *found_ops, int *found_len, int *found_exact, long *explored) {
    if (n > MAXN || max_depth > MAXLEN) return -1;
    double t0 = now();
    Grid start[MAXN], want[MAXN], cur[MAXN], next[MAXN];
    unpack(grids, n, start);
    unpack(wanted, n_train, want);
    Node *nodes = malloc(sizeof(Node) * (max_states + 1));
    unsigned char *arena = malloc(arena_bytes);
    long cap = max_states * 8 + 1;  /* states seen, kept or not: several times the states kept */
    uint64_t *seen = calloc(cap, sizeof(uint64_t));
    if (!nodes || !arena || !seen) { free(nodes); free(arena); free(seen); return -2; }
    long n_nodes = 1, used = packed_size(start, n);
    if (used > arena_bytes) { free(nodes); free(arena); free(seen); return -2; }
    pack(start, n, arena);
    nodes[0] = (Node){-1, -1, hash_grids(start, n), 0};
    seen_add(seen, cap, nodes[0].hash);
    long level_start = 0, level_end = 1, n_seen = 1;
    int found = 0;
    *explored = 0;
    for (int depth = 1; depth <= max_depth && !found; depth++) {
        for (long s = level_start; s < level_end && found < max_out; s++) {
            if (now() - t0 > max_seconds) goto done;
            unpack(arena + nodes[s].off, n, cur);
            for (int o = 0; o < n_ops && found < max_out; o++) {
                int ok = 1;
                for (int k = 0; k < n && ok; k++) ok = apply(ops[2 * o], ops[2 * o + 1], &cur[k], &next[k]);
                if (!ok) continue;
                (*explored)++;
                uint64_t h = hash_grids(next, n);
                if (n_seen * 4 >= cap * 3) goto done;  /* the table of seen states is full: stop here */
                if (!seen_add(seen, cap, h)) continue;
                n_seen++;
                int g = goal(next, n_train, want);
                if (g) {
                    int len = depth, p = (int)s, path[MAXLEN];
                    path[len - 1] = o;
                    for (int k = len - 2; k >= 0; k--) { path[k] = nodes[p].op; p = nodes[p].parent; }
                    memcpy(found_ops + found * MAXLEN, path, sizeof(int) * len);
                    found_len[found] = len;
                    found_exact[found] = g == 2;
                    found++;
                    continue;
                }
                long size = packed_size(next, n);
                if (depth == max_depth || n_nodes >= max_states || used + size > arena_bytes) continue;
                pack(next, n, arena + used);
                nodes[n_nodes++] = (Node){(int)s, o, h, used};
                used += size;
            }
        }
        level_start = level_end;
        level_end = n_nodes;
    }
done:
    free(nodes); free(arena); free(seen);
    return found;
}
