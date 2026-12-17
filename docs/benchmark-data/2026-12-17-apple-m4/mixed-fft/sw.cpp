#define USE_NEON
#define OTFFT_NAMESPACE OTFFT_NEON
#include "kern.inc"
#define OTFFT_TwoPhaseMixed OldMixed
#include "otfft_algo_twophasemixed.cpp"
#undef OTFFT_TwoPhaseMixed
#include <fftw3.h>
#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <map>
namespace OTFFT_NEON{namespace OTFFT_MixedRadix{extern std::unique_ptr<FFT_IF> instance();}}
typedef std::chrono::steady_clock Clk; using namespace OTFFT_NEON; using OTFFT::complex_t;
static complex_t* al(size_t n){void*p;if(posix_memalign(&p,16384,n*16+32768))abort();memset(p,0,n*16+32768);return(complex_t*)p;}
int main(int c,char**v){int T=atoi(v[1]),RR=atoi(v[2]);omp_set_num_threads(T);fftw_init_threads();fftw_plan_with_nthreads(T);
 for(int ai=3;ai<c;ai++){int N=atoi(v[ai]);complex_t*x=al(N),*y=al(N)+620,*in=al(N);for(int i=0;i<N;i++)in[i]=complex_t(((i*7919LL)%1013)/500.0-1,((i*104729LL)%997)/500.-1);
  struct K{std::string n;std::function<void()> f;std::vector<double>t;int loops=1;};std::vector<K> ks;
  fftw_complex*fx=fftw_alloc_complex(N);fftw_plan fp=fftw_plan_dft_1d(N,fx,fx,FFTW_FORWARD,FFTW_MEASURE);memcpy(fx,in,16*(size_t)N);ks.push_back({"fftw",[=]{fftw_execute(fp);}});
  std::shared_ptr<FFT_IF> mr(OTFFT_MixedRadix::instance().release());mr->setup(N);ks.push_back({"mixed",[=]{mr->fwdu(x,y);}});
  if(OldMixed::chooseM(N)){std::shared_ptr<FFT_IF> o(OldMixed::instance().release());o->setup(N);ks.push_back({"old",[=]{o->fwdu(x,y);}});}
  fftw_execute(fp);std::vector<double> ref((double*)fx,(double*)fx+2*N);
  double sq=sqrt(N);for(int M=16;M<=sq*3;M++)if(N%M==0&&M>=sq/8&&N/M>=16)for(int o=0;o<2;o++){gOddFirst=o;auto p=std::make_shared<OTFFT_TwoPhase::FFT0>();p->setupSplit(N,M,1<<30);
   memcpy(x,in,16*(size_t)N);p->fwd0(x,y);double e=0,m=0;for(int i=0;i<2*N;i++){e=std::max(e,fabs(((double*)x)[i]-ref[i]));m=std::max(m,fabs(ref[i]));}if(e>1e-13*m)printf("WRONG %d %d\n",N,M);
   ks.push_back({"M"+std::to_string(M)+(o?"_oddfirst":"_oddlast"),[=]{p->fwdu(x,y);}});}
  memcpy(x,in,16*(size_t)N);
  for(auto&k:ks)for(;;){auto t=Clk::now();for(int i=0;i<k.loops;i++)k.f();double e=std::chrono::duration<double,std::micro>(Clk::now()-t).count();if(e>1500||k.loops>100000)break;k.loops*=2;}
  for(int r=0;r<RR;r++)for(auto&k:ks){k.f();auto t=Clk::now();for(int i=0;i<k.loops;i++)k.f();k.t.push_back(std::chrono::duration<double,std::micro>(Clk::now()-t).count()/k.loops);}
  for(auto&k:ks){std::sort(k.t.begin(),k.t.end());printf("%d %d %s %.2f %.2f\n",N,T,k.n.c_str(),k.t[k.t.size()/2],k.t[0]);}fflush(stdout);free(x);free(in);}}
