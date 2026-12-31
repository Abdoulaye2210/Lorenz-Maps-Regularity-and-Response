/* Downward crossings of the plane z = 27 by a long orbit of the Lorenz equations (rho = 28): Taylor method of order 12
   with step 0.02; the crossing time is found by Newton's method on the Taylor polynomial.  usage: crossings N SEED > out (float64 pairs) */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define P 12
int main(int argc, char **argv){
  long N = atol(argv[1]); srand48(atoi(argv[2])); const double S = 10, R = 28, B = 8.0/3, H = 0.02, ZS = 27; double u[3] = {1 + drand48(), 1 + drand48(), 20 + 3*drand48()}; long c = 0, i = 0;
  while (c < N){ double x[P+1], y[P+1], z[P+1]; x[0]=u[0]; y[0]=u[1]; z[0]=u[2];
    for (int n = 0; n < P; n++){ double xz = 0, xy = 0; for (int k = 0; k <= n; k++){ xz += x[k]*z[n-k]; xy += x[k]*y[n-k]; }
      x[n+1] = S*(y[n]-x[n])/(n+1); y[n+1] = (R*x[n]-y[n]-xz)/(n+1); z[n+1] = (xy-B*z[n])/(n+1); }
    double X=x[P],Y=y[P],Z=z[P]; for (int n=P-1;n>=0;n--){ X=X*H+x[n]; Y=Y*H+y[n]; Z=Z*H+z[n]; }
    if (z[0] > ZS && Z <= ZS && i > 50000){ double t = H*(z[0]-ZS)/(z[0]-Z); for (int it=0; it<20; it++){ double f=z[P], d=0; for (int n=P-1;n>=0;n--){ d=d*t+f; f=f*t+z[n]; } double dt=(f-ZS)/d; t-=dt; if (fabs(dt)<1e-15) break; }
      double q[2]={x[P],y[P]}; for (int n=P-1;n>=0;n--){ q[0]=q[0]*t+x[n]; q[1]=q[1]*t+y[n]; } fwrite(q, 8, 2, stdout); c++; }
    u[0]=X; u[1]=Y; u[2]=Z; i++; }
  return 0; }
