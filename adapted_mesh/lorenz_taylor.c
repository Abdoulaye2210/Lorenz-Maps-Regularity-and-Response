/* Long simulations of the Lorenz equations and of the tangent equation with the Taylor method of order P = 12 and
   step H = 0.02, for 8 independent orbits at a time.  Prints, for every batch and orbit, the growth rate of a tangent
   vector (largest Lyapunov exponent) and the time average of z.
   usage: lorenz_taylor RHO BATCHES TIME_PER_BATCH SEED */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#ifndef P
#define P 12
#endif
#define H 0.02
typedef double v8 __attribute__((vector_size(64)));
static const double S = 10.0, B = 8.0 / 3.0; static double R;
static v8 one = {1,1,1,1,1,1,1,1};
/* one step; adds the integral of z over the step */
static inline void step(v8 *u, v8 *iz, const v8 *inv){
  v8 x[P+1], y[P+1], z[P+1], a[P+1], b[P+1], c[P+1];
  x[0]=u[0]; y[0]=u[1]; z[0]=u[2]; a[0]=u[3]; b[0]=u[4]; c[0]=u[5];
  v8 h1 = one * H;
  for (int n = 0; n < P; n++){
    v8 xz = x[0]*z[n], xy = x[0]*y[n], xc = x[0]*c[n], az = a[0]*z[n], xb = x[0]*b[n], ay = a[0]*y[n];
    for (int k = 1; k <= n; k++){ xz += x[k]*z[n-k]; xy += x[k]*y[n-k]; xc += x[k]*c[n-k]; az += a[k]*z[n-k]; xb += x[k]*b[n-k]; ay += a[k]*y[n-k]; }
    x[n+1] = S*(y[n]-x[n])*inv[n]; y[n+1] = (R*x[n]-y[n]-xz)*inv[n]; z[n+1] = (xy-B*z[n])*inv[n];
    a[n+1] = S*(b[n]-a[n])*inv[n]; b[n+1] = (R*a[n]-b[n]-xc-az)*inv[n]; c[n+1] = (xb+ay-B*c[n])*inv[n];
  }
  v8 X=x[P],Y=y[P],Z=z[P],A=a[P],BB=b[P],C=c[P],I1=z[P]*inv[P];
  for (int n = P-1; n >= 0; n--){ X=X*h1+x[n]; Y=Y*h1+y[n]; Z=Z*h1+z[n]; A=A*h1+a[n]; BB=BB*h1+b[n]; C=C*h1+c[n]; I1=I1*h1+z[n]*inv[n]; }
  u[0]=X; u[1]=Y; u[2]=Z; u[3]=A; u[4]=BB; u[5]=C; *iz += I1*h1;
}
int main(int argc, char **argv){
  R = atof(argv[1]); int nb = atoi(argv[2]); double Tb = atof(argv[3]); unsigned seed = atoi(argv[4]); srand48(seed);
  v8 inv[P+1]; for (int n = 0; n <= P; n++) inv[n] = one / (double)(n+1);
  v8 u[6]; for (int j = 0; j < 8; j++){ u[0][j] = 1.0 + drand48(); u[1][j] = 1.0 + drand48(); u[2][j] = 20.0 + 5*drand48(); u[3][j] = 1; u[4][j] = 0.3; u[5][j] = 0.1; }
  long nT = (long)(Tb / H + 0.5), nR = 50; v8 dz = {0};
  for (long i = 0; i < 50000; i++){ step(u, &dz, inv); if (i % nR == 0) for (int j = 0; j < 8; j++){ double q = sqrt(u[3][j]*u[3][j]+u[4][j]*u[4][j]+u[5][j]*u[5][j]); u[3][j]/=q; u[4][j]/=q; u[5][j]/=q; } }
  for (int j = 0; j < 8; j++){ double q = sqrt(u[3][j]*u[3][j]+u[4][j]*u[4][j]+u[5][j]*u[5][j]); u[3][j]/=q; u[4][j]/=q; u[5][j]/=q; }
  for (int t = 0; t < nb; t++){
    double g[8] = {0}; v8 iz = {0};
    for (long i = 1; i <= nT; i++){ step(u, &iz, inv);
      if (i % nR == 0 || i == nT) for (int j = 0; j < 8; j++){ double q = sqrt(u[3][j]*u[3][j]+u[4][j]*u[4][j]+u[5][j]*u[5][j]); g[j] += log(q); u[3][j]/=q; u[4][j]/=q; u[5][j]/=q; } }
    double T = nT * H; for (int j = 0; j < 8; j++) printf("%.12f %.12f\n", g[j]/T, iz[j]/T); fflush(stdout);
  }
  return 0;
}
