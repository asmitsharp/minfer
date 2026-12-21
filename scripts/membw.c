// membw.c - streaming-read memory bandwidth, CPU side.
//
// Build: clang -O2 -pthread -o membw scripts/membw.c
// Run:   ./membw <MiB> <threads> [reps]      e.g. ./membw 1024 4
//
// Each thread sums its own slice of one big array of u64. Four independent
// accumulators per thread, so the loop is limited by memory, not by the latency
// of one add chain (one accumulator measures the adder, not the memory).
// Reports the best and median GB/s over `reps` passes (1 GB = 1e9 bytes).

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const uint64_t *p;
    size_t n;
    uint64_t sum;
} job_t;

static void *sum_slice(void *arg) {
    job_t *j = (job_t *)arg;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    size_t i = 0;
    for (; i + 4 <= j->n; i += 4) {
        a += j->p[i];
        b += j->p[i + 1];
        c += j->p[i + 2];
        d += j->p[i + 3];
    }
    for (; i < j->n; i++) a += j->p[i];
    j->sum = a + b + c + d;
    return NULL;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <MiB> <threads> [reps]\n", argv[0]);
        return 2;
    }
    size_t mib = strtoul(argv[1], NULL, 10);
    int nt = atoi(argv[2]);
    int reps = argc > 3 ? atoi(argv[3]) : 10;
    if (mib == 0 || nt <= 0 || nt > 64 || reps <= 0) {
        fprintf(stderr, "bad arguments\n");
        return 2;
    }

    size_t bytes = mib << 20, n = bytes / sizeof(uint64_t);
    uint64_t *buf = malloc(bytes);
    if (!buf) { fprintf(stderr, "malloc failed\n"); return 1; }
    memset(buf, 1, bytes); // touch every page before timing

    pthread_t th[64];
    job_t jobs[64];
    double *gbs = malloc(sizeof(double) * reps);
    uint64_t check = 0;

    for (int r = 0; r < reps; r++) {
        double t0 = now();
        for (int t = 0; t < nt; t++) {
            size_t lo = n * t / nt, hi = n * (t + 1) / nt;
            jobs[t] = (job_t){buf + lo, hi - lo, 0};
            pthread_create(&th[t], NULL, sum_slice, &jobs[t]);
        }
        for (int t = 0; t < nt; t++) {
            pthread_join(th[t], NULL);
            check += jobs[t].sum;
        }
        gbs[r] = bytes / (now() - t0) / 1e9;
    }

    qsort(gbs, reps, sizeof(double), cmp);
    printf("size=%zu MiB threads=%d reps=%d  read GB/s: best %.1f  median %.1f  worst %.1f  (check %llu)\n",
           mib, nt, reps, gbs[reps - 1], gbs[reps / 2], gbs[0], (unsigned long long)(check & 0xff));
    free(gbs);
    free(buf);
    return 0;
}
