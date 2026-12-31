/* Leaf coordinate s of points (x, y) of the plane z = 27 for the Lorenz equations at rho = 28: the stable leaf of the
   return map through the point is followed until it meets the transversal T.   usage: leafcoord < points > out */
#include "../flow/leafp.h"
int main(void){
  double SE = 9.846096810243971; dT[0] = 0.530472568753277; dT[1] = 0.847702102038387; nT[0] = dT[1]; nT[1] = -dT[0]; RH = 28.0; ZS = 27.0; HS = 2e-3; TS = 1.6;
  double x, y; while (scanf("%lf %lf", &x, &y) == 2){ int ok; double hit[2]; double st = trace_to_T(x, y, &ok, hit); printf("%.12f %.12f %.12f %d\n", x, y, st / SE, ok); fflush(stdout); }
  return 0; }
