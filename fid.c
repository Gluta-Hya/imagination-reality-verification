/* Fidelity-balance simulators (hot loops in C).
   mode 0: exponential decay with partial recovery, order per cycle: decay then contact.
   mode 1: power-law decay with full recovery, F = rho * (1+u)^(-b), u = age since contact.
   mode 2: exponential decay with full recovery (same as mode 0 with mu = 1), computed from age.
   usage: fid mode c param mu rho T seed  -> prints long-run mean of F (after burn-in)        */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static uint64_t s[2];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next(void) {            /* xoroshiro128+ */
    const uint64_t s0 = s[0]; uint64_t s1 = s[1]; const uint64_t r = s0 + s1;
    s1 ^= s0; s[0] = rotl(s0, 24) ^ s1 ^ (s1 << 16); s[1] = rotl(s1, 37); return r;
}
static inline double unif(void) { return (next() >> 11) * 0x1.0p-53; }

int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "usage\n"); return 1; }
    int mode = atoi(argv[1]); double c = atof(argv[2]), par = atof(argv[3]);
    double mu = atof(argv[4]), rho = atof(argv[5]); long T = atol(argv[6]);
    uint64_t seed = strtoull(argv[7], 0, 10);
    s[0] = seed * 0x9E3779B97F4A7C15ULL + 1; s[1] = seed ^ 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < 20; i++) next();
    long burn = T / 20; double sum = 0.0, F = rho; long u = 0; long nanflag = 0;
    for (long t = 0; t < T + burn; t++) {
        if (mode == 0) {
            F *= (1.0 - par);                       /* decay; may become tiny but never NaN */
            if (unif() < c) F += mu * (rho - F);    /* partial recovery */
        } else {
            u += 1;
            if (unif() < c) u = 0;                  /* full recovery resets age */
            if (mode == 1) F = rho * pow(1.0 + (double)u, -par);
            else           F = rho * exp((double)u * log1p(-par));  /* (1-lam)^u without ratio */
        }
        if (isnan(F)) nanflag++;
        if (t >= burn) sum += F;
    }
    printf("%.10f %ld\n", sum / (double)T, nanflag);
    return 0;
}
