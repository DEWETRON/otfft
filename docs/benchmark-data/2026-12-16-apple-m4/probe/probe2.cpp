// Times the algorithm classes of the NEON backend directly, with the work buffer at a chosen distance from the
// input. usage: probe algo|offset THREADS MINLOG MAXLOG ROUNDS [OFFSET]
// algo: every class at one offset. offset: some classes at the offsets 0, 64, 192, ... modulo 16384.
// One line per result: log2N class offset threads median_us min_us, for one fwd0 plus one invn.
#include "otfft_class_check.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
namespace OTFFT_NEON {
namespace OTFFT_AVXDIF4 { extern std::unique_ptr<FFT_IF> instance(); }
namespace OTFFT_MixedRadix { extern std::unique_ptr<FFT_IF> instance(); }
namespace OTFFT_TwoPhaseMixed { extern std::unique_ptr<FFT_IF> instance(); int chooseM(int n) noexcept; }
namespace OTFFT_AVXDIT4 { extern std::unique_ptr<FFT_IF> instance(); }
}
using namespace OTFFT_NEON;
typedef std::chrono::steady_clock Clock;
typedef std::unique_ptr<FFT_IF> (*Make)();
static const struct { const char* name; Make make; } K[] = {
 {"DIF4",OTFFT_AVXDIF4::instance},{"DIT4",OTFFT_AVXDIT4::instance},{"DIF8",OTFFT_AVXDIF8::instance},{"DIT8",OTFFT_AVXDIT8::instance},
 {"DIF16",OTFFT_AVXDIF16::instance},{"DIT16",OTFFT_AVXDIT16::instance},{"SixStep",OTFFT_SixStep::instance},{"TwoPhase",OTFFT_TwoPhase::instance},{"FourStep",OTFFT_FourStep::instance}};
static double us(Clock::time_point t){ return std::chrono::duration<double,std::micro>(Clock::now()-t).count(); }

// usage: probe2 pow2|mixed THREADS ROUNDS OFFSET[,OFFSET..] N N N ...   (N is log2 for pow2)
int main(int c,char** v){
  const bool mixed=!strcmp(v[1],"mixed"); const int T=atoi(v[2]),R=atoi(v[3]); std::vector<int> offs; { char* p=v[4]; while(*p){ offs.push_back(strtol(p,&p,10)); if(*p==',')p++; } }
  omp_set_num_threads(T);
  for(int a=5;a<c;a++){
    const int l=atoi(v[a]); const size_t n=mixed?size_t(l):size_t(1)<<l; void *px,*py; if(posix_memalign(&px,16384,n*16)||posix_memalign(&py,16384,n*16+32768)) return 1;
    OTFFT::complex_t* x=(OTFFT::complex_t*)px;
    for(size_t i=0;i<n;i++) x[i]=OTFFT::complex_t(double((i*7)%11)-5,double((i*5)%13)-6);
    memset(py,0,n*16+32768);
    struct Case{const char* name;int off;int loops;std::vector<double> t;std::shared_ptr<FFT_IF> f;}; std::vector<Case> cs;
    for(int k=0;k<(mixed?2:8);k++){
      if(mixed&&k==1&&OTFFT_TwoPhaseMixed::chooseM(l)==0) continue;
      if(!mixed&&(k==2||k==4||k==5)) continue;
      std::shared_ptr<FFT_IF> f(mixed?(k?OTFFT_TwoPhaseMixed::instance():OTFFT_MixedRadix::instance()).release():K[k].make().release());
      try{ if(mixed) f->setup(l); else f->setup2(l);}catch(std::exception&){continue;}
      for(int o:offs) cs.push_back({mixed?(k?"TwoPhaseMixed":"Mixed"):K[k].name,o,1,{},f});
    }
    for(int r=-1;r<R;r++) for(auto& s:cs){
      OTFFT::complex_t* y=(OTFFT::complex_t*)((char*)py+s.off);
      if(r<0){ for(;;){ auto t=Clock::now(); for(int j=0;j<s.loops;j++){s.f->fwd0(x,y);s.f->invn(x,y);} double e=us(t); if(e>=1500||s.loops>(1<<22)) break; s.loops*=2; } continue; }
      s.f->fwd0(x,y);s.f->invn(x,y);
      auto t=Clock::now(); for(int j=0;j<s.loops;j++){s.f->fwd0(x,y);s.f->invn(x,y);} s.t.push_back(us(t)/s.loops);
    }
    for(auto& s:cs){ std::sort(s.t.begin(),s.t.end()); printf("%d %s %d %d %.5g %.5g\n",l,s.name,s.off,T,s.t[s.t.size()/2],s.t[0]); }
    fflush(stdout); free(px); free(py);
  }
}
