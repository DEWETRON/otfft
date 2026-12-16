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
namespace OTFFT_AVXDIT4 { extern std::unique_ptr<FFT_IF> instance(); }
}
using namespace OTFFT_NEON;
typedef std::chrono::steady_clock Clock;
typedef std::unique_ptr<FFT_IF> (*Make)();
static const struct { const char* name; Make make; } K[] = {
 {"DIF4",OTFFT_AVXDIF4::instance},{"DIT4",OTFFT_AVXDIT4::instance},{"DIF8",OTFFT_AVXDIF8::instance},{"DIT8",OTFFT_AVXDIT8::instance},
 {"DIF16",OTFFT_AVXDIF16::instance},{"DIT16",OTFFT_AVXDIT16::instance},{"SixStep",OTFFT_SixStep::instance},{"TwoPhase",OTFFT_TwoPhase::instance},{"FourStep",OTFFT_FourStep::instance}};
static double us(Clock::time_point t){ return std::chrono::duration<double,std::micro>(Clock::now()-t).count(); }
int main(int c,char** v){
  if(c<6) return 1;
  const bool scan=!strcmp(v[1],"offset"); const int T=atoi(v[2]),lo=atoi(v[3]),hi=atoi(v[4]),R=atoi(v[5]); const int off=c>6?atoi(v[6]):1728;
  omp_set_num_threads(T);
  for(int l=lo;l<=hi;l++){
    const size_t n=size_t(1)<<l; void *px,*py; if(posix_memalign(&px,16384,n*16)||posix_memalign(&py,16384,n*16+32768)) return 1;
    OTFFT::complex_t* x=(OTFFT::complex_t*)px;
    for(size_t i=0;i<n;i++) x[i]=OTFFT::complex_t(double((i*7)%11)-5,double((i*5)%13)-6);
    memset(py,0,n*16+32768);
    struct Case{int k;int off;int loops;std::vector<double> t;std::shared_ptr<FFT_IF> f;}; std::vector<Case> cs;
    for(int k=0;k<9;k++){
      if(k==8&&T>1) continue;
      std::shared_ptr<FFT_IF> f(K[k].make().release()); try{ f->setup2(l);}catch(std::exception&){continue;}
      if(!scan) cs.push_back({k,off,1,{},f});
      else if(k<3||k==4) for(int o: {0,64,128,256,512,1024,1728,2048,3072,4096,4096+1728,6144,8192,8192+1728,12288,12288+1728,16320}) cs.push_back({k,o,1,{},f});
    }
    const double target = scan?1500:4000;
    for(int r=-1;r<R;r++) for(auto& s:cs){
      OTFFT::complex_t* y=(OTFFT::complex_t*)((char*)py+s.off);
      if(r<0){ for(;;){ auto t=Clock::now(); for(int j=0;j<s.loops;j++){s.f->fwd0(x,y);s.f->invn(x,y);} double e=us(t); if(e>=target||s.loops>(1<<22)) break; s.loops*=2; } continue; }
      s.f->fwd0(x,y);s.f->invn(x,y);
      auto t=Clock::now(); for(int j=0;j<s.loops;j++){s.f->fwd0(x,y);s.f->invn(x,y);} s.t.push_back(us(t)/s.loops);
    }
    for(auto& s:cs){ std::sort(s.t.begin(),s.t.end()); printf("%d %s %d %d %.5g %.5g\n",l,K[s.k].name,s.off,T,s.t[s.t.size()/2],s.t[0]); }
    fflush(stdout); free(px); free(py);
  }
}
