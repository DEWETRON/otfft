// usage: lp THREADS N...   one line: kind threads N median_us, through the public API
#include "otfft.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using C=std::chrono::steady_clock;
int main(int c,char**v){int t=atoi(v[1]);omp_set_num_threads(t);
 for(int ai=2;ai<c;ai++){const int n=atoi(v[ai]);const size_t s=n;auto f=OTFFT::Factory::createComplexFFT(n);
  auto*x=(OTFFT::complex_t*)OTFFT::simd_malloc(s*16),*y=(OTFFT::complex_t*)OTFFT::simd_malloc(s*16),*in=(OTFFT::complex_t*)OTFFT::simd_malloc(s*16);auto*r=(double*)OTFFT::simd_malloc(s*8),*o=(double*)OTFFT::simd_malloc(s*8);
  for(int i=0;i<n;i++){in[i]=OTFFT::complex_t((i*7%11)-5,(i*5%13)-6);r[i]=in[i].Re;}
  // batches of loops; pre() restores the input and is timed on its own and taken off
  auto run=[&](const char*k,auto pre,auto g){int L=1;for(;;L*=2){auto b=C::now();for(int i=0;i<L;i++){pre();g();}if(std::chrono::duration<double,std::micro>(C::now()-b).count()>600||L>100000)break;}
   std::vector<double> a;double tot=0;while((tot<2.5e4&&a.size()<60)||a.size()<7){double u=0;if(L==1){pre();auto b=C::now();g();u=std::chrono::duration<double,std::micro>(C::now()-b).count();}
     else{auto b=C::now();for(int i=0;i<L;i++){pre();g();}auto m=C::now();for(int i=0;i<L;i++)pre();auto e=C::now();u=(std::chrono::duration<double,std::micro>(m-b).count()-std::chrono::duration<double,std::micro>(e-m).count())/L;}
     a.push_back(u);tot+=u*L;}std::sort(a.begin(),a.end());printf("%s %d %d %.4f\n",k,t,n,a[a.size()/2]);};
  if(!getenv("REALONLY")){run("complex",[&]{memcpy(x,in,s*16);},[&]{f->fwd0(x);});run("cinv",[&]{memcpy(x,in,s*16);},[&]{f->inv0(x);});}
  if(n%2==0){auto q=OTFFT::Factory::createRealFFT(n);auto d=OTFFT::Factory::createDCT(n);run("real",[&]{memcpy(o,r,s*8);},[&]{q->fwd0(o,y);});q->fwd0(r,in);run("rinv",[&]{memcpy(y,in,s*16);},[&]{q->inv0(y,o);});run("dct",[&]{memcpy(o,r,s*8);},[&]{d->fwd0(o);});}
  OTFFT::simd_free(x);OTFFT::simd_free(y);OTFFT::simd_free(in);OTFFT::simd_free(r);OTFFT::simd_free(o);}}
