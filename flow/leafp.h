/* Stable-leaf utilities for the Lorenz return map on the plane z = 27. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double SG=10.0,RH=28.0,BT=8.0/3.0, ZS=27.0;   /* RH, ZS set at run time */
static double TS=2.0, HS=1e-3;          /* time horizon and step for the strong stable direction */
static inline void vf(const double*u,double*d){ d[0]=SG*(u[1]-u[0]); d[1]=RH*u[0]-u[1]-u[0]*u[2]; d[2]=u[0]*u[1]-BT*u[2]; }
/* 12-dim: state + 3x3 matrix M (row-major m[3+3i+j]), M' = J M */
static inline void f12(const double*u,double*d){
  vf(u,d);
  double J[3][3]={{-SG,SG,0},{RH-u[2],-1,-u[0]},{u[1],u[0],-BT}};
  for(int i=0;i<3;i++) for(int j=0;j<3;j++){ double s=0; for(int k=0;k<3;k++) s+=J[i][k]*u[3+3*k+j]; d[3+3*i+j]=s; }
}
static inline void rk4n(void(*F)(const double*,double*),double*u,int n,double h){
  double k1[12],k2[12],k3[12],k4[12],t[12]; int i;
  F(u,k1); for(i=0;i<n;i++) t[i]=u[i]+0.5*h*k1[i];
  F(t,k2); for(i=0;i<n;i++) t[i]=u[i]+0.5*h*k2[i];
  F(t,k3); for(i=0;i<n;i++) t[i]=u[i]+h*k3[i];
  F(t,k4); for(i=0;i<n;i++) u[i]+=h*(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6.0;
}
/* Jacobi eigen-decomposition of symmetric 3x3 A; returns eigenvector of smallest eigenvalue */
static void smallest_eigvec(double A[3][3], double v[3]){
  double V[3][3]={{1,0,0},{0,1,0},{0,0,1}};
  for(int sweep=0;sweep<60;sweep++){
    double off=fabs(A[0][1])+fabs(A[0][2])+fabs(A[1][2]); if(off<1e-300) break;
    for(int p=0;p<2;p++) for(int q=p+1;q<3;q++){
      if(fabs(A[p][q])<1e-300) continue;
      double th=0.5*atan2(2*A[p][q],A[q][q]-A[p][p]); double c=cos(th),s=sin(th);
      for(int k=0;k<3;k++){ double akp=A[k][p],akq=A[k][q]; A[k][p]=c*akp-s*akq; A[k][q]=s*akp+c*akq; }
      for(int k=0;k<3;k++){ double apk=A[p][k],aqk=A[q][k]; A[p][k]=c*apk-s*aqk; A[q][k]=s*apk+c*aqk; }
      for(int k=0;k<3;k++){ double vkp=V[k][p],vkq=V[k][q]; V[k][p]=c*vkp-s*vkq; V[k][q]=s*vkp+c*vkq; }
    }
  }
  int m=0; for(int i=1;i<3;i++) if(A[i][i]<A[m][m]) m=i;
  for(int k=0;k<3;k++) v[k]=V[k][m];
}
/* unit direction of the stable leaf of the return map through (x,y,27) */
static void stable_dir(double x,double y,double out[2]){
  double u[12]={x,y,ZS, 1,0,0, 0,1,0, 0,0,1};
  int n=(int)(TS/HS+0.5); for(int i=0;i<n;i++) rk4n(f12,u,12,HS);
  double A[3][3]; for(int i=0;i<3;i++) for(int j=0;j<3;j++){ double s=0; for(int k=0;k<3;k++) s+=u[3+3*k+i]*u[3+3*k+j]; A[i][j]=s; }
  double v[3]; smallest_eigvec(A,v);
  double q[3]={x,y,ZS},X[3]; vf(q,X);
  double w0=X[2]*v[0]-v[2]*X[0], w1=X[2]*v[1]-v[2]*X[1]; double nn=hypot(w0,w1);
  out[0]=w0/nn; out[1]=w1/nn;
}
/* transversal T: line through (0,0) with unit direction dT; normal nT */
static double dT[2]={0.530472568753321,0.847702102038359}, nT[2]={0.847702102038359,-0.530472568753321};
static double DL=0.05;
static inline double gT(const double p[2]){ return nT[0]*p[0]+nT[1]*p[1]; }
static void oriented_dir(const double p[2], const double prev[2], double out[2]){
  stable_dir(p[0],p[1],out); if(out[0]*prev[0]+out[1]*prev[1]<0){ out[0]=-out[0]; out[1]=-out[1]; }
}
/* trace the stable leaf through (x,y) until it meets T; returns position along T (s-tilde); ok=0 on failure */
static double trace_to_T(double x,double y,int*ok,double hit[2]){
  double p[2]={x,y}, d[2]; stable_dir(x,y,d);
  double g0=gT(p); if(fabs(g0)<1e-14){ *ok=1; if(hit){hit[0]=x;hit[1]=y;} return dT[0]*x+dT[1]*y; }
  /* orient so that |g| decreases */
  double rate=nT[0]*d[0]+nT[1]*d[1]; if((g0>0&&rate>0)||(g0<0&&rate<0)){ d[0]=-d[0]; d[1]=-d[1]; }
  for(int it=0; it<2000; it++){
    double h=DL, k1[2],k2[2],k3[2],k4[2],q[2], pn[2];
    /* adapt last step to not overshoot too much: estimate distance */
    double g=gT(p); double r=fabs(nT[0]*d[0]+nT[1]*d[1]); if(r>1e-3 && fabs(g)/r < h) h=fabs(g)/r*1.0000001;
    oriented_dir(p,d,k1);
    q[0]=p[0]+0.5*h*k1[0]; q[1]=p[1]+0.5*h*k1[1]; oriented_dir(q,k1,k2);
    q[0]=p[0]+0.5*h*k2[0]; q[1]=p[1]+0.5*h*k2[1]; oriented_dir(q,k2,k3);
    q[0]=p[0]+h*k3[0]; q[1]=p[1]+h*k3[1]; oriented_dir(q,k3,k4);
    pn[0]=p[0]+h*(k1[0]+2*k2[0]+2*k3[0]+k4[0])/6; pn[1]=p[1]+h*(k1[1]+2*k2[1]+2*k3[1]+k4[1])/6;
    double gn=gT(pn);
    d[0]=k4[0]; d[1]=k4[1];
    if(fabs(gn)<1e-12 || (gn>0)!=(g>0)){
      /* final correction: one Newton-type step along local direction */
      double dd[2]; oriented_dir(pn,d,dd); double rr=nT[0]*dd[0]+nT[1]*dd[1];
      if(fabs(rr)>1e-6){ double t=-gn/rr; pn[0]+=t*dd[0]; pn[1]+=t*dd[1]; }
      *ok=1; if(hit){hit[0]=pn[0];hit[1]=pn[1];} return dT[0]*pn[0]+dT[1]*pn[1];
    }
    p[0]=pn[0]; p[1]=pn[1];
  }
  *ok=0; return NAN;
}
/* first downward crossing of z=ZS starting from u0 (3-dim), returns crossing point and time */
static int next_cross(const double u0[3], double h, double out[3], double*tau){
  double u[3]={u0[0],u0[1],u0[2]}, t=0; int started=(u[2]>ZS+1e-9)?1:0;
  /* need to leave the plane first if starting on it */
  for(long i=0;i<4000000;i++){
    double up[3]={u[0],u[1],u[2]}; rk4n(vf,u,3,h); t+=h;
    if(up[2]>ZS && u[2]<=ZS && t>1e-6){
      double a=0,b=1,za=up[2]-ZS,zb=u[2]-ZS,th=0,w[3];
      for(int it=0;it<80;it++){ th=a-za*(b-a)/(zb-za); w[0]=up[0];w[1]=up[1];w[2]=up[2]; rk4n(vf,w,3,th*h);
        double zw=w[2]-ZS; if(fabs(zw)<1e-14) break; if((zw>0)==(za>0)){a=th;za=zw;} else {b=th;zb=zw;} }
      out[0]=w[0];out[1]=w[1];out[2]=w[2]; *tau=t-h+th*h; return 1;
    }
  }
  (void)started; return 0;
}
