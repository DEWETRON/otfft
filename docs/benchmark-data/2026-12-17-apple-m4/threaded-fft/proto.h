#pragma once
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#define AI inline __attribute__((always_inline))
typedef float64x2_t V; typedef std::complex<double> cd;
static AI V ld(const double*p){return vld1q_f64(p);} static AI void st(double*p,V v){vst1q_f64(p,v);}
static AI V cm(V w,V v){return vcmlaq_rot90_f64(vcmlaq_f64(vdupq_n_f64(0),w,v),w,v);}
static AI V pj(V a,V b){return vcaddq_rot90_f64(a,b);} static AI V mj(V a,V b){return vcaddq_rot270_f64(a,b);}
template<int r> struct BF;
template<> struct BF<2>{static AI void f(V*a){V t=a[1];a[1]=vsubq_f64(a[0],t);a[0]=vaddq_f64(a[0],t);}};
template<> struct BF<4>{static AI void f(V*a){V p=vaddq_f64(a[0],a[2]),m=vsubq_f64(a[0],a[2]),q=vaddq_f64(a[1],a[3]),n=vsubq_f64(a[1],a[3]);
 a[0]=vaddq_f64(p,q);a[2]=vsubq_f64(p,q);a[1]=mj(m,n);a[3]=pj(m,n);}};
template<> struct BF<8>{static AI void f(V*a){
 V s04=vaddq_f64(a[0],a[4]),d04=vsubq_f64(a[0],a[4]),s26=vaddq_f64(a[2],a[6]),d26=vsubq_f64(a[2],a[6]);
 V s15=vaddq_f64(a[1],a[5]),d15=vsubq_f64(a[1],a[5]),s37=vaddq_f64(a[3],a[7]),d37=vsubq_f64(a[3],a[7]);
 V e0=vaddq_f64(s04,s26),e1=vsubq_f64(s04,s26),o0=vaddq_f64(s15,s37),o1=vsubq_f64(s15,s37);
 a[0]=vaddq_f64(e0,o0);a[4]=vsubq_f64(e0,o0);a[2]=mj(e1,o1);a[6]=pj(e1,o1);
 V u0=mj(d04,d26),u1=pj(d04,d26),v0=mj(d15,d37),v1=pj(d15,d37); V t1=mj(v0,v0),t3=pj(v1,v1); const double h=0.70710678118654752440;
 a[1]=vfmaq_n_f64(u0,t1,h);a[5]=vfmsq_n_f64(u0,t1,h);a[3]=vfmsq_n_f64(u1,t3,h);a[7]=vfmaq_n_f64(u1,t3,h);}};
template<int r> static AI void loadrow(V*a,const double*in,size_t st2){if constexpr(r==8){for(int k=0;k<8;k++)a[k]=ld(in+st2*k);}else for(int k=0;k<r;k++)a[k]=ld(in+st2*k);}
// core pass: rows of C values, row j at in+IS*j (complex units); s=C*s0; input rows grouped s0 contiguous when not first
template<int r,int C,bool first> static void core(int n,int s,const double*in,size_t IS,double*out,const double*tw){
 const int m=n/r;
 for(int p=0;p<m;p++,tw+=2*(r-1)){
  V w[r]; for(int i=1;i<r;i++)w[i]=ld(tw+2*(i-1));
  const double*ip=in+2*(first?IS*p:size_t(s)*p); const size_t step=2*(first?IS*m:size_t(s)*m); double*op=out+2*size_t(s)*r*p;
  const int S=first?C:s;
  for(int q=0;q<S;q++){V a[r];loadrow<r>(a,ip+2*q,step);BF<r>::f(a);st(op+2*q,a[0]);
#pragma clang loop unroll(full)
   for(int i=1;i<r;i++)st(op+2*(q+size_t(s)*i),cm(w[i],a[i]));}
 }}
struct Plan1{int L;std::vector<int> rad;std::vector<std::vector<double>> tw;
 void make(int l){L=l;int n=1<<l;int e=l;std::vector<int> f; // 8s first, rest 4/2
  while(e>=3&&e!=4&&!(e==5&&0)){f.push_back(8);e-=3;} while(e>=2){f.push_back(4);e-=2;} if(e)f.push_back(2);
  rad=f;for(size_t i=0;i+1<f.size();i++){int r=f[i],m=n/r;std::vector<double> t;for(int p=0;p<m;p++)for(int k=1;k<r;k++){double a=-2*M_PI*double(p)*k/n;t.push_back(cos(a));t.push_back(sin(a));}tw.push_back(t);n=m;}}};
template<int C> static double* passes(const Plan1&P,const double*in,size_t IS,double*a,double*b,int&s){ // all but the last pass; returns where data is
 int n=1<<P.L;s=C;double*o=a,*other=b;const double*i=in;
 for(size_t k=0;k+1<P.rad.size();k++){const double*tw=P.tw[k].data();int r=P.rad[k];
  if(k==0){if(r==8)core<8,C,true>(n,s,i,IS,o,tw);else core<4,C,true>(n,s,i,IS,o,tw);}
  else{if(r==8)core<8,C,false>(n,s,i,0,o,tw);else core<4,C,false>(n,s,i,0,o,tw);}
  i=o;std::swap(o,other);n/=r;s*=r;}
 return const_cast<double*>(i);}
template<int r,int C> static void last2(int M,const double*in,double*out,size_t OS){ // rows to out+OS*k
 const int J=M/r;for(int j=0;j<J;j++)for(int c=0;c<C;c++){V a[r];loadrow<r>(a,in+2*(size_t(C)*j+c),2*size_t(C)*J);BF<r>::f(a);
#pragma clang loop unroll(full)
  for(int i=0;i<r;i++)st(out+2*(OS*(j+size_t(J)*i)+c),a[i]);}}
template<int r,int C,int TW> static void last1(int M,int R,int r0,const double*in,double*y,const double*tc,const double*tb,double scale){
 const int J=M/r;double*o=y+2*size_t(r0)*C;
 for(int j=0;j<J;j++){V b[r];double*d[r];const double*t[r];
  for(int i=0;i<r;i++){int k=j+J*i;if(TW==1)b[i]=vmulq_n_f64(ld(tb+2*k),scale);d[i]=o+2*(size_t(k/C)*C*R+k%C);t[i]=tc+2*size_t(k)*C;}
  for(int c=0;c<C;c++){V a[r];loadrow<r>(a,in+2*(size_t(C)*j+c),2*size_t(C)*J);BF<r>::f(a);
#pragma clang loop unroll(full)
   for(int i=0;i<r;i++){V w=ld(t[i]+2*c);if(TW==1)w=cm(b[i],w);st(d[i]+2*size_t(C)*c,cm(w,a[i]));}}}}
static double* al(size_t n){void*p;if(posix_memalign(&p,16384,n*16+16384))abort();memset(p,0,n*16+16384);return(double*)p;}
// TW 0: full table of N factors, 1: base (N/C) times column (M*C) ; SCH 0 static, 1 dynamic
template<int C> struct Two{int l,lm,M,R,N,TW;bool dyn;Plan1 P1,P2;double*tc,*tb,*tiles;size_t ts;int nt;double scale;
 Two(int l_,int lm_,int TW_,bool d):l(l_),lm(lm_),M(1<<lm_),R(1<<(l_-lm_)),N(1<<l_),TW(TW_),dyn(d){P1.make(lm);P2.make(l-lm);nt=omp_get_max_threads();scale=1/sqrt(double(N));
  ts=size_t(M>R?M:R)*C+1024+64;tiles=al(2*ts*nt);
  auto u=[&](long long e,double*p,double sc){long double a=-2*M_PIl*(e%N)/N;p[0]=sc*cosl(a);p[1]=sc*sinl(a);};
  if(TW==0){tc=al(N);tb=nullptr;for(int s=0;s<R/C;s++)for(int k=0;k<M;k++)for(int c=0;c<C;c++)u((long long)(s*C+c)*k,tc+2*(size_t(s)*M*C+size_t(k)*C+c),scale);}
  else{tc=al(size_t(M)*C);tb=al(N/C);for(int k=0;k<M;k++)for(int c=0;c<C;c++)u((long long)c*k,tc+2*(size_t(k)*C+c),1);
   for(int s=0;s<R/C;s++)for(int k=0;k<M;k++)u((long long)s*C*k,tb+2*(size_t(s)*M+k),1);}}
 static constexpr long double M_PIl=3.14159265358979323846264338327950288L;
 void p1(int i,const double*x,double*y,double*a,double*b){int s;double*z=passes<C>(P1,x+2*size_t(i)*C,R,a,b,s);const int r=P1.rad.back();
  const double*c=TW?tc:tc+2*size_t(i)*M*C;const double*d=TW?tb+2*size_t(i)*M:nullptr;
#define L1(q) if(r==q){if(TW)last1<q,C,1>(M,R,i*C,z,y,c,d,scale);else last1<q,C,0>(M,R,i*C,z,y,c,d,scale);}
  L1(8)L1(4)L1(2)}
 void p2(int i,double*y,double*x,double*a,double*b){int s;double*z=passes<C>(P2,y+2*size_t(i)*C*R,C,a,b,s);const int r=P2.rad.back();double*o=x+2*size_t(i)*C;
  if(r==8)last2<8,C>(R,z,o,M);else if(r==4)last2<4,C>(R,z,o,M);else last2<2,C>(R,z,o,M);}
 void run(const double*in,double*x,double*y,double*tm=nullptr){alignas(128) std::atomic<int> n1{0};alignas(128) std::atomic<int> n2{0};const int S1=R/C,S2=M/C;
#pragma omp parallel num_threads(nt)
  {int t=omp_get_thread_num();double*a=tiles+4*ts*t,*b=a+2*ts;
   if(dyn){for(int i;(i=n1.fetch_add(1,std::memory_order_relaxed))<S1;)p1(i,in,y,a,b);
#pragma omp barrier
    for(int i;(i=n2.fetch_add(1,std::memory_order_relaxed))<S2;)p2(i,y,x,a,b);}
   else{
#pragma omp for schedule(static)
    for(int i=0;i<S1;i++)p1(i,in,y,a,b);
#pragma omp for schedule(static) nowait
    for(int i=0;i<S2;i++)p2(i,y,x,a,b);}
  }}};
