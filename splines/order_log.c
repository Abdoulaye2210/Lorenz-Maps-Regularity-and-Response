/* Differences of order k+1 in the parameter of the invariant density of the odd Lorenz maps
     f(s) = -1 + G(s^alpha),  G(u) = a u + c u^m,  along the family c -> c (1 + eps):
     E(delta) = || sum_{i=0}^{k+1} (-1)^i binom(k+1,i) h_{i delta} ||_{L^1},  delta = delta0 2^{-j}.
   The density is represented by its distribution function H(y) = int_{-1}^y h, a fixed point of
     (P H)(y) = H(min(psi_+(y),1)) - H(0) + 1 - H(psi_+(-y))   (odd map: psi_-(y) = -psi_+(-y)),
   interpolated by not-a-knot cubic splines on N cells of [-1,1]; the L^1 norms are computed from the
   masses of the cells.  Extended precision (long double).
   Usage: order_log alpha a c m k N delta0 J      prints  h(0)  and  j delta E  */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
typedef long double R;
static int N; static R d, *cp, *den;                      /* tridiagonal factors */

static void factor(void) {                                /* rows: (1,2), (1,4,1), ..., (2,1) */
    cp = malloc((N + 1) * sizeof(R)); den = malloc((N + 1) * sizeof(R));
    den[0] = 1; cp[0] = 2;
    for (int i = 1; i < N; i++) { den[i] = 4 - cp[i - 1]; cp[i] = 1 / den[i]; }
    den[N] = 1 - 2 * cp[N - 1];
}
static void slopes(const R *H, R *s) {                    /* d * S'(y_i) */
    s[0] = (5 * (H[1] - H[0]) + (H[2] - H[1])) / 2;
    for (int i = 1; i < N; i++) s[i] = (3 * (H[i + 1] - H[i - 1]) - s[i - 1]) / den[i];
    s[N] = ((5 * (H[N] - H[N - 1]) + (H[N - 1] - H[N - 2])) / 2 - 2 * s[N - 1]) / den[N];
    for (int i = N - 1; i >= 0; i--) s[i] -= cp[i] * s[i + 1];
}
static R solve(R al, R a, R c, int m, R *H) {
    int mid = N / 2; int *k = malloc((N + 1) * sizeof(int));
    R *w0 = malloc(4 * (N + 1) * sizeof(R)), *s = malloc((N + 1) * sizeof(R)), *A = malloc((N + 1) * sizeof(R)), *Hn = malloc((N + 1) * sizeof(R));
    R f1 = -1 + a + c, u = 0;
    for (int i = 0; i <= N; i++) {
        R y = -1 + i * d, t = 1 + y, p;
        if (i == 0) p = 0;
        else if (y >= f1) p = 1;
        else {                                            /* Newton for G(u) = t, started from the last value */
            if (u <= 0) u = t / a;
            if (u > 1) u = 1;
            for (int q = 0; q < 100; q++) {
                R g = a * u + c * powl(u, m) - t, g1 = a + m * c * powl(u, m - 1), du = g / g1;
                u -= du; if (u < 0) u = 1e-30L; if (u > 1) u = 1;
                if (fabsl(du) < 1e-19L) break;
            }
            p = powl(u, 1 / al);
        }
        R x = (p + 1) / d; int j = (int)floorl(x); if (j > N - 1) j = N - 1; if (j < 0) j = 0; R z = x - j;
        k[i] = j; R z2 = z * z, z3 = z2 * z;
        w0[4 * i] = 2 * z3 - 3 * z2 + 1; w0[4 * i + 1] = z3 - 2 * z2 + z; w0[4 * i + 2] = -2 * z3 + 3 * z2; w0[4 * i + 3] = z3 - z2;
    }
    for (int i = 0; i <= N; i++) H[i] = (R)i / N;
    R best = 1; int still = 0, it;
    for (it = 0; it < 5000; it++) {
        slopes(H, s); R e = 0;
        for (int i = 0; i <= N; i++) { int j = k[i]; const R *w = w0 + 4 * i; A[i] = H[j] * w[0] + s[j] * w[1] + H[j + 1] * w[2] + s[j + 1] * w[3] - H[mid]; }
        A[0] = 0;
        for (int i = 0; i <= N; i++) Hn[i] = A[i] + 1 - (A[N - i] + H[mid]);
        for (int i = 0; i <= N; i++) { R v = (Hn[i] + 1 - Hn[N - i]) / 2; if (i == 0) v = 0; if (i == N) v = 1; if (i == mid) v = 0.5L; s[i] = v; }
        for (int i = 0; i <= N; i++) { R q = fabsl(s[i] - H[i]); if (q > e) e = q; H[i] = s[i]; }
        if (e > 0.5L * best) still++; else still = 0;
        if (e < best) best = e;
        if (e < 1e-19L || (e < 1e-14L && still > 15)) break;
    }
    slopes(H, s); R h0 = s[mid] / d;
    free(k); free(w0); free(s); free(A); free(Hn); return h0;
}
int main(int argc, char **argv) {
    R al = strtold(argv[1], 0), a = strtold(argv[2], 0), c = strtold(argv[3], 0); int m = atoi(argv[4]), k = atoi(argv[5]);
    N = atoi(argv[6]); R d0 = strtold(argv[7], 0); int J = atoi(argv[8]); d = 2.0L / N; factor();
    int M = (k + 1) << (J - 1); R **H = calloc(M + 1, sizeof(R *));                   /* eps = q d0 2^{-(J-1)} */
    R b[12]; b[0] = 1; for (int i = 1; i <= k + 1; i++) b[i] = -b[i - 1] * (k + 2 - i) / i;
    for (int j = 0; j < J; j++) {
        R del = d0 * powl(2, -j);
        for (int i = 0; i <= k + 1; i++) { int q = i << (J - 1 - j); if (!H[q]) { H[q] = malloc((N + 1) * sizeof(R)); R h0 = solve(al, a, c * (1 + i * del), m, H[q]); if (q == 0) printf("h0 %.18Lg\n", h0); } }
        R E = 0;
        for (int l = 0; l < N; l++) { R v = 0; for (int i = 0; i <= k + 1; i++) { R *h = H[i << (J - 1 - j)]; v += b[i] * (h[l + 1] - h[l]); } E += fabsl(v); }
        printf("%d %.18Lg %.18Lg\n", j, del, E); fflush(stdout);
    }
    return 0;
}
