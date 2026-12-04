#include <fftw3.h>
#include <stdio.h>
#include <stdlib.h>
int main(int c,char**v){int n=atoi(v[1]),t=atoi(v[2]);
 fftw_init_threads(); fftw_plan_with_nthreads(t);
 fftw_complex*in=fftw_alloc_complex(n),*out=fftw_alloc_complex(n);
 for(int i=0;i<n;i++){in[i][0]=i%7;in[i][1]=i%3;}
 fftw_plan p=fftw_plan_dft_1d(n,in,out,FFTW_FORWARD,FFTW_MEASURE);
 printf("complex n=%d threads=%d\n",n,t); fftw_print_plan(p); printf("\n");
 return 0;}
