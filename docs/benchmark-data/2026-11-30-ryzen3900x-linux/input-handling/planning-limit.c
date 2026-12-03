#include <fftw3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return x<y?-1:x>y;}
int main(){struct{const char*k;int n;}c[]={{"r2c",1<<20},{"r2c",1000000},{"r2c",1<<22},{"c2c",1<<22},{"dct",1<<22}};
 for(int i=0;i<5;i++)for(int lim=0;lim<2;lim++){int n=c[i].n;fftw_forget_wisdom();fftw_set_timelimit(lim?10.0:FFTW_NO_TIMELIMIT);
 double*a=fftw_alloc_real(2*n+2),*b=fftw_alloc_real(2*n+2);double t0=now();
 fftw_plan p= c[i].k[0]=='d'?fftw_plan_r2r_1d(n,a,b,FFTW_REDFT10,FFTW_MEASURE): c[i].k[0]=='r'?fftw_plan_dft_r2c_1d(n,a,(fftw_complex*)b,FFTW_MEASURE):fftw_plan_dft_1d(n,(fftw_complex*)a,(fftw_complex*)b,FFTW_FORWARD,FFTW_MEASURE);
 double pl=now()-t0;for(int j=0;j<2*n;j++)a[j]=((j*7919)%2001-1000)/1000.0;double v[21];for(int r=0;r<21;r++){t0=now();fftw_execute(p);v[r]=now()-t0;}qsort(v,21,sizeof*v,cmp);
 printf("%s N=%7d limit=%-4s plan %5.1f s, median run %7.2f ms\n",c[i].k,n,lim?"10s":"none",pl,v[10]*1e3);fflush(stdout);fftw_destroy_plan(p);fftw_free(a);fftw_free(b);}}
