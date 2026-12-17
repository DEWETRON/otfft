// Copyright (c) 2015, OK おじさん(岡久卓也)
// Copyright (c) 2015, OK Ojisan(Takuya OKAHISA)
// Copyright (c) 2017 to the present, DEWETRON GmbH
// OTFFT Implementation Version 9.5
// based on Stockham FFT algorithm
// from OK Ojisan(Takuya OKAHISA), source: http://www.moon.sannet.ne.jp/okahisa/stockham/stockham.html

using namespace OTFFT;
using namespace OTFFT_MISC;

/******************************************************************************
*  Complex FFT
******************************************************************************/

struct FFT0
{
    std::unique_ptr<FFT_IF> obj;
    int N, log_N;

    FFT0() noexcept;
    FFT0(int n);
    ~FFT0() noexcept;

    // realInner: the complex FFT inside the real FFT (RFFT), which picks its algorithm differently (D38)
    // oneThread: the plan is run inside a parallel region by one thread (RealDIT, D50): the algorithm
    // is chosen as for one OpenMP thread
    void setup(int n, bool realInner = false, bool oneThread = false);

    void fwd(complex_vector  x, complex_vector y) const noexcept;
    void fwd0(complex_vector x, complex_vector y) const noexcept;
    void fwdu(complex_vector x, complex_vector y) const noexcept;
    void fwdn(complex_vector x, complex_vector y) const noexcept;
    void inv(complex_vector  x, complex_vector y) const noexcept;
    void inv0(complex_vector x, complex_vector y) const noexcept;
    void invu(complex_vector x, complex_vector y) const noexcept;
    void invn(complex_vector x, complex_vector y) const noexcept;

    // x = fwd0 of the N values at in (in is only read; it must not overlap x or y): without a
    // copy when the algorithm supports it (FFT_IF::fwd0From, D45), otherwise copy and fwd0
    void fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept;
};

class FFT : public ComplexFFT
{
public:
    FFT() noexcept;
    FFT(int n);
    ~FFT();

    void setup(int n) override;

    void fwd(complex_vector  x) const noexcept override;
    void fwd0(complex_vector x) const noexcept override;
    void fwdu(complex_vector x) const noexcept override;
    void fwdn(complex_vector x) const noexcept override;
    void inv(complex_vector  x) const noexcept override;
    void inv0(complex_vector x) const noexcept override;
    void invu(complex_vector x) const noexcept override;
    void invn(complex_vector x) const noexcept override;

private:
    // The work buffer, moved inside its allocation so that its distance to x is a fixed value
    // modulo 4096 bytes (decision D31), 16384 with the NEON backend (D83).
    complex_t* workFor(complex_vector x) const noexcept;

    FFT0 fft;
    simd_array<complex_t> work;
    complex_t* y;
    // set instead of fft and work for lengths with a large prime factor (see FFT::setup)
    std::unique_ptr<ComplexFFT> bluestein;
};

/******************************************************************************
*  Real FFT
******************************************************************************/

// The forward real FFT by decimation in time (D50), used by RFFT for some lengths with one thread
// (RealDIT::selected). The N real values are read as h = N/2 complex values; these are split into
// P = 8 sequences of length m = h/P, which are transformed independently, and one pass combines
// them with the real/complex split into all N outputs.
//
// A work area of n values is allocated with workSize(n) values; placeWork gives the place in it whose distance
// to the data x is the one of decisions D31 and D83 (defined in otfft_algo.cpp).
int workSize(int n) noexcept;
complex_t* placeWork(complex_t* buffer, const complex_t* x) noexcept;

class RealDIT
{
public:
    static const int P = 8;

    // whether RFFT::setup uses this class for the length n now (thread count, backend, length)
    static bool selected(int n) noexcept;

    explicit RealDIT(int n);

    // y[0..N-1] = scale * (the forward spectrum of x). x is read before y is written, so they may overlap.
    void fwd(const_double_vector x, complex_vector y, double scale) const noexcept;

private:
    int N, h, m, ms;                  // ms: the distance of the sequences in blocks (m plus padding)
    FFT0 sub;                         // the plan of length m, made for one thread
    simd_array<complex_t> blocks;     // the P sequences, P*ms values
    simd_array<complex_t> twiddles;   // per k1 in [1, m/2): 16 values, see otfft_algo_realdit.cpp
    simd_array<complex_t> edge;       // W_h^(j*k) for the columns k1 = 0 and m/2: 2*P*P values
    int nareas;                       // NEON: the number of work areas, one per thread of the plan, at most P (D91)
    simd_array<complex_t> areas;      // the work areas of the sequences, nareas times workSize(m) values
};

class RFFT : public RealFFT
{
public:
    RFFT() noexcept;
    RFFT(int n);
    ~RFFT();

    void setup(int n) override;

    void fwd(const_double_vector  x, complex_vector y) const noexcept override;
    void fwd0(const_double_vector x, complex_vector y) const noexcept override;
    void fwdu(const_double_vector x, complex_vector y) const noexcept override;
    void fwdn(const_double_vector x, complex_vector y) const noexcept override;
    void inv(complex_vector  x, double_vector y) const noexcept override;
    void inv0(complex_vector x, double_vector y) const noexcept override;
    void invu(complex_vector x, double_vector y) const noexcept override;
    void invn(complex_vector x, double_vector y) const noexcept override;

private:
    static const int OMP_THRESHOLD   = 1<<20;
    static const int OMP_THRESHOLD_W = 1<<16;

    void inner(const_double_vector x, complex_vector z, complex_vector y) const noexcept;
    // The work area of the inner FFT, whose data is the upper half of the spectrum array s: the lower
    // half of s, or the plan's own buffer at a fixed distance from the data (D90).
    complex_t* innerWork(complex_vector s) const noexcept;

    int N;
    bool parallelSplit; // the split of the forward functions runs on all threads (D44)
    FFT0 fft;
    simd_array<complex_t> weight;
    complex_t* U;
    simd_array<complex_t> work;     // the work buffer of the inner FFT if ownWork (D90)
    bool ownWork;
    std::unique_ptr<RealDIT> dit;   // set: the forward functions use it (D50)
};

/******************************************************************************
*  DCT
******************************************************************************/

struct DCT0
{
    static const int OMP_THRESHOLD   = 1<<20;
    static const int OMP_THRESHOLD_W = 1<<16;

    int N;
    RFFT rfft;
    simd_array<complex_t> weight;
    complex_t* V;

    DCT0() noexcept;
    DCT0(int n);
    ~DCT0();

    void setup(int n);

    void fwd(double_vector  x, double_vector y, complex_vector z) const noexcept;
    void fwd0(double_vector x, double_vector y, complex_vector z) const noexcept;
    void fwdn(double_vector x, double_vector y, complex_vector z) const noexcept;
    void inv(double_vector  x, double_vector y, complex_vector z) const noexcept;
    void inv0(double_vector x, double_vector y, complex_vector z) const noexcept;
    void invn(double_vector x, double_vector y, complex_vector z) const noexcept;
};

class DCT : public RealDCT
{
public:
    DCT() noexcept;
    DCT(int n);
    ~DCT();

    void setup(int n) override;

    void fwd(double_vector  x) const noexcept override;
    void fwd0(double_vector x) const noexcept override;
    void fwdn(double_vector x) const noexcept override;
    void inv(double_vector  x) const noexcept override;
    void inv0(double_vector x) const noexcept override;
    void invn(double_vector x) const noexcept override;

private:
    int N;
    DCT0 dct;
    simd_array<double> work1;
    simd_array<complex_t> work2;
    double* y;
    complex_t* z;
};

/******************************************************************************
*  Bluestein's FFT
******************************************************************************/

class Bluestein : public ComplexFFT
{
public:
    Bluestein() noexcept;
    Bluestein(int n);
    ~Bluestein();

    void setup(int n) override;

    void fwd(complex_vector  x) const noexcept override;
    void fwd0(complex_vector x) const noexcept override;
    void fwdu(complex_vector x) const noexcept override;
    void fwdn(complex_vector x) const noexcept override;
    void inv(complex_vector  x) const noexcept override;
    void inv0(complex_vector x) const noexcept override;
    void invu(complex_vector x) const noexcept override;
    void invn(complex_vector x) const noexcept override;

private:
    static const int OMP_THRESHOLD   = 1<<15;
    static const int OMP_THRESHOLD_W = 1<<16;

    // all eight functions: chirp, FFT of length L, product with the kernel's spectrum, inverse FFT,
    // chirp and scale (D41)
    void transform(complex_vector x, bool inverse, double scale) const noexcept;

public:
    // the length of the convolution for 2N-1 = m with the current thread count (D42)
    static int paddedLength(int m) noexcept;

private:

    int N, L;
    FFT fft;
    simd_array<complex_t> work1;
    simd_array<complex_t> kernel;   // the spectrum of the chirp kernel, times 1/L (made in setup)
    simd_array<complex_t> chirp;    // W_2N^(p^2), p < N
    complex_t* a;
    complex_t* B;
    complex_t* c;
};
