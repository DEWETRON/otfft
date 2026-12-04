#include <fftw3.h>
#include <stdio.h>
#include <stdlib.h>
int main(int c,char**v){int n=atoi(v[1]),t=atoi(v[2]);
 fftw_init_threads(); fftw_plan_with_nthreads(t);
 double*in=fftw_alloc_real(n); fftw_complex*out=fftw_alloc_complex(n/2+1);
 for(int i=0;i<n;i++)in[i]=i%7;
 fftw_plan p=fftw_plan_dft_r2c_1d(n,in,out,FFTW_MEASURE);
 printf("real n=%d threads=%d\n",n,t); fftw_print_plan(p); printf("\n");
 return 0;}
