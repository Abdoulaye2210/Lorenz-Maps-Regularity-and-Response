/* Long-orbit reference statistics for the Lorenz flow: mean return time to {z=27, downward},
   top Lyapunov exponent, mean of z; batch means for error bars. usage: lstats h nbatch returns_per_batch seed */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double S=10.0,R=28.0,B=8.0/3.0, ZS=27.0;
static inline void field(const double *u,double *d){
  d[0]=S*(u[1]-u[0]); d[1]=R*u[0]-u[1]-u[0]*u[2]; d[2]=u[0]*u[1]-B*u[2];
  d[3]=S*(u[4]-u[3]); d[4]=(R-u[2])*u[3]-u[4]-u[0]*u[5]; d[5]=u[1]*u[3]+u[0]*u[4]-B*u[5]; }
static inline void rk4(double *u,double h){ double k1[6],k2[6],k3[6],k4[6],t[6]; int i;
  field(u,k1); for(i=0;i<6;i++) t[i]=u[i]+0.5*h*k1[i]; field(t,k2); for(i=0;i<6;i++) t[i]=u[i]+0.5*h*k2[i];
  field(t,k3); for(i=0;i<6;i++) t[i]=u[i]+h*k3[i]; field(t,k4); for(i=0;i<6;i++) u[i]+=h*(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6.0; }
int main(int argc,char**argv){
  double h=atof(argv[1]); int nb=atoi(argv[2]); long rpb=atol(argv[3]); double seed=atof(argv[4]); R=atof(argv[5]); ZS=R-1.0;
  double u[6]={1.0+seed,1.0,20.0, 1.0,0.0,0.0};
  for(long i=0;i<(long)(500.0/h);i++){ rk4(u,h); double n=sqrt(u[3]*u[3]+u[4]*u[4]+u[5]*u[5]); u[3]/=n;u[4]/=n;u[5]/=n; }
  /* advance to a crossing */
  while(1){ double z0=u[2]; rk4(u,h); if(z0>ZS && u[2]<=ZS) break; }
  double sT=0,sT2=0,sL=0,sL2=0,sZ=0,sZ2=0;
  for(int b=0;b<nb;b++){
    double T=0, logg=0, zi=0; long k=0;
    while(k<rpb){
      double z0=u[2];
      rk4(u,h); T+=h; zi+=0.5*h*(z0+u[2]);
      if(z0>ZS && u[2]<=ZS) k++;
      double n=u[3]*u[3]+u[4]*u[4]+u[5]*u[5]; if(n>1e100){ n=sqrt(n); logg+=log(n); u[3]/=n;u[4]/=n;u[5]/=n; }
    }
    double n=sqrt(u[3]*u[3]+u[4]*u[4]+u[5]*u[5]); logg+=log(n); u[3]/=n;u[4]/=n;u[5]/=n;
    double mt=T/rpb, l1=logg/T, mz=zi/T;
    printf("batch %d  meanret %.9f  lambda1 %.9f  meanz %.9f\n",b,mt,l1,mz); fflush(stdout);
    sT+=mt; sT2+=mt*mt; sL+=l1; sL2+=l1*l1; sZ+=mz; sZ2+=mz*mz;
  }
  double m1=sT/nb,m2=sL/nb,m3=sZ/nb;
  printf("FINAL h=%g nb=%d rpb=%ld : meanret %.9f +- %.2e  lambda1 %.9f +- %.2e  meanz %.9f +- %.2e\n",h,nb,rpb,
    m1,sqrt((sT2/nb-m1*m1)/(nb-1)),m2,sqrt((sL2/nb-m2*m2)/(nb-1)),m3,sqrt((sZ2/nb-m3*m3)/(nb-1)));
  return 0;
}
