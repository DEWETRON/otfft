#include "proto.h"
#include "otfft.h"
#include <fftw3.h>
#include <chrono>
#include <cstdio>
#include <functional>
#include <algorithm>
#include <string>
#include <memory>
typedef std::chrono::steady_clock Clk;
int main(int c,char**v){int T=atoi(v[1]),lo=atoi(v[2]),hi=atoi(v[3]),RR=c>4?atoi(v[4]):15;omp_set_num_threads(T);fftw_init_threads();fftw_plan_with_nthreads(T);
 for(int l=lo;l<=hi;l++){int N=1<<l;double*x=al(N),*y0=al(N),*y=y0+1240,*in=al(N);for(int i=0;i<2*N;i++)in[i]=((i*7919LL)%1013)/500.0-1;
  struct K{std::string n;std::function<void()> f;std::vector<double>t;int loops=1;};std::vector<K> ks;
  auto pl=OTFFT::Factory::createComplexFFT(N,OTFFT::OptimizationType::OPTIMIZED_FFT_NEON);auto*pp=pl.get();
  ks.push_back({"otfft",[=]{pp->fwdu((OTFFT::complex_t*)x);}});
  fftw_complex*fx=fftw_alloc_complex(N);fftw_plan fp=fftw_plan_dft_1d(N,fx,fx,FFTW_FORWARD,FFTW_MEASURE);
  memcpy(fx,in,16*N);ks.push_back({"fftw",[=]{fftw_execute(fp);}});
  std::vector<double> ref(2*N);{fftw_execute(fp);memcpy(ref.data(),fx,16*N);}
  std::vector<std::shared_ptr<void>> keep;
  auto add=[&](auto*p,std::string n){keep.push_back(std::shared_ptr<void>(p,[](void*){}));memcpy(x,in,16*N);p->run(x,x,y);double e=0,m=0;for(int i=0;i<2*N;i++){e=std::max(e,fabs(x[i]*sqrt(N)-ref[i]));m=std::max(m,fabs(ref[i]));}
   if(e>1e-13*m)printf("WRONG %s %g\n",n.c_str(),e/m);ks.push_back({n,[=]{p->run(x,x,y);}});};
  for(int lm=l/2-1;lm<=(l+1)/2+1;lm++){std::string n="m"+std::to_string(lm);
   add(new Two<8>(l,lm,1,true),n+"_c8");if(l>=18)add(new Two<16>(l,lm,1,true),n+"_c16");
   if(l<=19&&T>4&&lm==(l+1)/2)for(int cap:{2,4,6}){auto*p=new Two<8>(l,lm,1,true);p->nt=cap;add(p,n+"_c8_cap"+std::to_string(cap));}}
  memcpy(x,in,16*N);
  for(auto&k:ks)for(;;){auto t=Clk::now();for(int i=0;i<k.loops;i++)k.f();double e=std::chrono::duration<double,std::micro>(Clk::now()-t).count();if(e>2500||k.loops>100000)break;k.loops*=2;}
  for(int r=0;r<RR;r++)for(auto&k:ks){k.f();auto t=Clk::now();for(int i=0;i<k.loops;i++)k.f();k.t.push_back(std::chrono::duration<double,std::micro>(Clk::now()-t).count()/k.loops);}
  for(auto&k:ks){std::sort(k.t.begin(),k.t.end());printf("%d T%d %-18s %9.1f %9.1f\n",l,T,k.n.c_str(),k.t[k.t.size()/2],k.t[0]);}fflush(stdout);
 }}
