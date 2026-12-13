// Copyright (c) 2015, OK おじさん(岡久卓也)
// Copyright (c) 2015, OK Ojisan(Takuya OKAHISA)
// Copyright (c) 2017 to the present, DEWETRON GmbH
// OTFFT Implementation Version 9.5
// based on Stockham FFT algorithm
// from OK Ojisan(Takuya OKAHISA), source: http://www.moon.sannet.ne.jp/okahisa/stockham/stockham.html

using namespace OTFFT;

// Below this length the serial Stockham classes (DIF4, DIF8, DIF16, mixed radix) read the input of
// fwd0From in their first pass instead of a copy (D67). From 2^14 up it gained nothing in probes (real
// FFT of 2^15 to 2^16: 1.00 to 1.02), so the copy stays there.
constexpr int FWD0_FROM_MAX = 1 << 14;

// Those first passes load whole SIMD registers with aligned loads, so in must be aligned to the register
// width of the backend this file is compiled for (simd_malloc gives 32 bytes without AVX-512 in the
// caller's flags); otherwise fwd0From returns false and the caller copies.
#if defined(__AVX512F__)
constexpr int FWD0_FROM_ALIGN_MASK = 63;
#elif defined(__AVX__)
constexpr int FWD0_FROM_ALIGN_MASK = 31;
#else
constexpr int FWD0_FROM_ALIGN_MASK = 15;
#endif

typedef struct FFT_IF
{
    virtual ~FFT_IF() = default;

    virtual void setup(int n) = 0;
    virtual void setup2(int n) = 0;
    virtual void fwd(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void fwd0(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void fwdu(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void fwdn(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void inv(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void inv0(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void invu(complex_vector x, complex_vector y) const noexcept = 0;
    virtual void invn(complex_vector x, complex_vector y) const noexcept = 0;

    // fwd0 of the N values at in, written to x (D45): an algorithm that reads its input only once,
    // in its first pass, reads it from in and saves the caller a copy. in is only read and must not
    // overlap x or y. Returns false (and does nothing) if the algorithm cannot.
    virtual bool fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept
    {
        (void)in; (void)x; (void)y;
        return false;
    }
} FFT_IF;
