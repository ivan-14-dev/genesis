/* Matrix products with bfloat16 weights for genesis.external.qwen: y[T, n_out] = x[T, n_in] . W[n_out, n_in]^T.
   Weights stay in bfloat16 (a quarter of the memory of doubles), each row is widened to float once and used for
   every input row; the output rows are shared out among threads. */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const uint16_t *w; const float *x; double *y; int T, n_in, n_out, o0, o1; } job_t;

static inline float bf(uint16_t v) { union { uint32_t u; float f; } c; c.u = ((uint32_t)v) << 16; return c.f; }

static void *run(void *arg) {
    job_t *j = (job_t *)arg;
    float *row = (float *)malloc(sizeof(float) * (size_t)j->n_in);
    if (!row) return NULL;
    for (int o = j->o0; o < j->o1; o++) {
        const uint16_t *src = j->w + (size_t)o * j->n_in;
        for (int i = 0; i < j->n_in; i++) row[i] = bf(src[i]);
        for (int t = 0; t < j->T; t++) {
            const float *xt = j->x + (size_t)t * j->n_in;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int i = 0;
            for (; i + 8 <= j->n_in; i += 8)
                for (int k = 0; k < 8; k++) acc[k] += row[i + k] * xt[i + k];
            float s = 0;
            for (int k = 0; k < 8; k++) s += acc[k];
            for (; i < j->n_in; i++) s += row[i] * xt[i];
            j->y[(size_t)t * j->n_out + o] = s;
        }
    }
    free(row);
    return NULL;
}

int qw_gemm_bf16(const uint16_t *w, const double *x, double *y, int T, int n_in, int n_out, int threads) {
    float *xf = (float *)malloc(sizeof(float) * (size_t)T * n_in);
    if (!xf) return -1;
    for (size_t i = 0; i < (size_t)T * n_in; i++) xf[i] = (float)x[i];
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    pthread_t th[64];
    job_t jobs[64];
    int per = (n_out + threads - 1) / threads;
    int started = 0;
    for (int k = 0; k < threads; k++) {
        int o0 = k * per, o1 = o0 + per > n_out ? n_out : o0 + per;
        if (o0 >= o1) break;
        jobs[k] = (job_t){w, xf, y, T, n_in, n_out, o0, o1};
        if (k == threads - 1 || pthread_create(&th[k], NULL, run, &jobs[k]) != 0) { run(&jobs[k]); jobs[k].T = -1; }
        started++;
    }
    for (int k = 0; k < started; k++)
        if (jobs[k].T != -1 && k != threads - 1) pthread_join(th[k], NULL);
    free(xf);
    return 0;
}

void qw_row_bf16(const uint16_t *w, int row, int n, double *out) {
    const uint16_t *src = w + (size_t)row * n;
    for (int i = 0; i < n; i++) out[i] = bf(src[i]);
}
