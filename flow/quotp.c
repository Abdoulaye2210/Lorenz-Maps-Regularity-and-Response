/* Quotient map f, leaf-constant roof r and leaf-constant integral of z, on the transversal T.
   usage: quot SE file_with_s_values > out    (SE = |s~| of the endpoint leaf) */
#include "leafp.h"
static double HR=1e-4;
/* integrate from u (on z=ZS) to the next downward crossing; accumulates int z dt; returns time */
static double flow_to_next(double u[3], double *zint){
  double t=0, zi=0;
  for(long i=0;i<50000000;i++){
    double up[3]={u[0],u[1],u[2]}; rk4n(vf,u,3,HR); t+=HR; 
    if(up[2]>ZS && u[2]<=ZS && t>1e-3){
      double a=0,b=1,za=up[2]-ZS,zb=u[2]-ZS,th=0,w[3];
      for(int it=0;it<80;it++){ th=a-za*(b-a)/(zb-za); w[0]=up[0];w[1]=up[1];w[2]=up[2]; rk4n(vf,w,3,th*HR);
        double zw=w[2]-ZS; if(fabs(zw)<1e-15) break; if((zw>0)==(za>0)){a=th;za=zw;} else {b=th;zb=zw;} }
      /* z-integral: trapezoid over full steps already added; add partial step */
      zi += 0.5*th*HR*(up[2]+w[2]);
      u[0]=w[0];u[1]=w[1];u[2]=w[2]; *zint+=zi; return t-HR+th*HR;
    }
    zi += 0.5*HR*(up[2]+u[2]);
  }
  return NAN;
}
int main(int argc,char**argv){
  /* usage: quotp RHO file_with_s_values NRET  -- the transversal and |E| are computed for this RHO */
  RH=atof(argv[1]); ZS=RH-1.0; FILE*fp=fopen(argv[2],"r"); int NRET=(argc>3)?atoi(argv[3]):4;
  double lu=(-(SG+1)+sqrt((SG-1)*(SG-1)+4*SG*RH))/2;              /* unstable eigenvalue at the origin */
  double v0=SG, v1=SG+lu, nv=sqrt(v0*v0+v1*v1);
  double w[3]={-1e-10*v0/nv,-1e-10*v1/nv,0}; double h=1e-5; int down=0; double zprev=w[2];
  for(long it=0; it<100000000; it++){ double wo[3]={w[0],w[1],w[2]}; rk4n(vf,w,3,h);
    if(wo[2]>ZS && w[2]<=ZS){ /* first downward crossing: bisection in the step */
      double a=0,b=h; for(int k=0;k<80;k++){ double m=0.5*(a+b); double t[3]={wo[0],wo[1],wo[2]}; rk4n(vf,t,3,m); if(t[2]>ZS) a=m; else b=m; }
      double t[3]={wo[0],wo[1],wo[2]}; rk4n(vf,t,3,0.5*(a+b)); w[0]=t[0]; w[1]=t[1]; w[2]=t[2]; down=1; break; }
    zprev=w[2]; }
  (void)zprev; if(!down){ fprintf(stderr,"no crossing\n"); return 1; }
  if(w[0]>0){ w[0]=-w[0]; w[1]=-w[1]; }   /* use the symmetric crossing with x<0, as in the paper */
  double SE=sqrt(w[0]*w[0]+w[1]*w[1]); dT[0]=-w[0]/SE; dT[1]=-w[1]/SE; nT[0]=dT[1]; nT[1]=-dT[0];
  fprintf(stderr,"rho=%.6f  E=(%.12f, %.12f)  |E|=%.15f  dT=(%.15f, %.15f)\n",RH,w[0],w[1],SE,dT[0],dT[1]);
  double s;
  while(fscanf(fp,"%lf",&s)==1){
    double p[3]={s*SE*dT[0], s*SE*dT[1], ZS}, q[3]={p[0],p[1],p[2]}, zi1=0;
    double tau=flow_to_next(q,&zi1);
    int ok; double hit[2]; double st=trace_to_T(q[0],q[1],&ok,hit); double fs=st/SE;
    /* leaf-constant roof and z-integral via asymptotic lag between orbit of p and orbit of p'=T(f(s)) */
    double a[3]={p[0],p[1],p[2]}, b[3]={fs*SE*dT[0], fs*SE*dT[1], ZS};
    double ta=0, tb=0, za=0, zb=0; double ra[16], zz[16];
    ta+=flow_to_next(a,&za);                /* first return of p */
    for(int n=0;n<NRET;n++){ ta+=flow_to_next(a,&za); tb+=flow_to_next(b,&zb); ra[n]=ta-tb; zz[n]=za-zb; }
    printf("%.17g %.17g %.17g %.17g %.17g %.3e %.3e %d\n", s, fs, ra[NRET-1], zz[NRET-1], tau,
           fabs(ra[NRET-1]-ra[NRET-2]), fabs(zz[NRET-1]-zz[NRET-2]), ok);
    fflush(stdout);
  }
  return 0;
}
