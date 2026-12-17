#include "otfft.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using C=std::chrono::steady_clock;
int main(int c,char**v){ int t=atoi(v[1]),lo=atoi(v[2]),hi=atoi(v[3]); omp_set_num_threads(t); std::vector<int> ns; for(int e=lo;e<=hi;e++){ns.push_back(1<<e); } for(int n:{10080,24000,49152,100000,196608,480000,1000000,3000000}) if(n>=(1<<lo)&&n<=(1<<hi)) ns.push_back(n);
 for(int n:ns){ auto r=OTFFT::Factory::createRealFFT(n); auto d=OTFFT::Factory::createDCT(n); double*x=(double*)OTFFT::simd_malloc(n*8),*o=(double*)OTFFT::simd_malloc(n*8); auto*y=(OTFFT::complex_t*)OTFFT::simd_malloc(n*16ul),*s=(OTFFT::complex_t*)OTFFT::simd_malloc(n*16ul);
  for(int i=0;i<n;i++)x[i]=(i*7%11)-5; r->fwd0(x,y); memcpy(s,y,n*16ul);
  auto run=[&](const char*k,auto pre,auto f){ std::vector<double> a; double tot=0; for(int i=0;i<4000&&(tot<6e4||i<9);i++){ pre(); auto b=C::now(); f(); double u=std::chrono::duration<double,std::micro>(C::now()-b).count(); a.push_back(u); tot+=u;} std::sort(a.begin(),a.end()); printf("%s %d %d %.4f\n",k,t,n,a[a.size()/2]); };
  run("fwd",[]{},[&]{r->fwd0(x,y);}); run("fwdfresh",[&]{memcpy(o,x,n*8);memcpy(x,o,n*8);},[&]{r->fwd0(x,y);}); run("inv",[&]{memcpy(y,s,n*16ul);},[&]{r->inv0(y,o);});
  run("dct",[&]{memcpy(o,x,n*8);},[&]{d->fwd0(o);}); run("idct",[&]{memcpy(o,x,n*8);},[&]{d->inv0(o);});
  OTFFT::simd_free(x);OTFFT::simd_free(o);OTFFT::simd_free(y);OTFFT::simd_free(s);} }
