// Scratch prototype: time the phases of RFFT::fwd0 (copy, inner complex FFT, split, mirror)
// with serial or parallel copy and split/mirror, against the library call, in one process.
#include "otfft.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using OTFFT::complex_t;

struct Times { double copy = 0, fft = 0, split = 0, mirror = 0, total = 0; };

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv)
{
    const int N = argc > 1 ? std::atoi(argv[1]) : 262144;
    const int T = argc > 2 ? std::atoi(argv[2]) : 12;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 400;
    omp_set_num_threads(T);
    const int Nh = N / 2, Nq = N / 4;

    double* x = static_cast<double*>(aligned_alloc(64, sizeof(double) * N));
    complex_t* y = static_cast<complex_t*>(aligned_alloc(64, sizeof(complex_t) * N));
    complex_t* yl = static_cast<complex_t*>(aligned_alloc(64, sizeof(complex_t) * N));
    for (int i = 0; i < N; ++i) x[i] = std::sin(0.001 * i) + 0.3 * std::cos(0.37 * i);
    std::vector<complex_t> U(Nq + 1);
    for (int p = 0; p <= Nq; ++p)
    {
        const double t = 2 * M_PI * p / N;
        U[p] = complex_t((1 + std::sin(t)) / 2, std::cos(t) / 2);
    }
    auto rfft = OTFFT::Factory::createRealFFT(N);
    auto cfft = OTFFT::Factory::createComplexFFT(Nh);
    complex_t* z = y + Nh;

    auto run = [&](bool parCopy, bool parSplit, Times& t, bool fused = false) {
        double t0 = omp_get_wtime();
        if (parCopy)
        {
#pragma omp parallel for schedule(static)
            for (int p = 0; p < Nh; ++p) z[p] = complex_t(x[2 * p], x[2 * p + 1]);
        }
        else
            for (int p = 0; p < Nh; ++p) z[p] = complex_t(x[2 * p], x[2 * p + 1]);
        double t1 = omp_get_wtime();
        cfft->fwd0(OTFFT::complex_vector{z});
        double t2 = omp_get_wtime();
        const complex_t z0 = z[0];
        y[0] = complex_t(z0.Re + z0.Im, 0);
        z[0] = complex_t(z0.Re - z0.Im, 0);
        auto splitk = [&](int k) {
            const complex_t a = z[k];
            const complex_t zb = z[Nh - k];
            const complex_t b(zb.Re, -zb.Im);
            const complex_t d(a.Re - b.Re, a.Im - b.Im);
            const complex_t c(U[k].Re * d.Re - U[k].Im * d.Im, U[k].Re * d.Im + U[k].Im * d.Re);
            y[k] = complex_t(a.Re - c.Re, a.Im - c.Im);
            y[Nh - k] = complex_t(b.Re + c.Re, -(b.Im + c.Im));
        };
        double t3, t4;
        auto fusedk = [&](int k) {
            const complex_t a = z[k];
            const complex_t zb = z[Nh - k];
            const complex_t b(zb.Re, -zb.Im);
            const complex_t d(a.Re - b.Re, a.Im - b.Im);
            const complex_t c(U[k].Re * d.Re - U[k].Im * d.Im, U[k].Re * d.Im + U[k].Im * d.Re);
            const complex_t lo(a.Re - c.Re, a.Im - c.Im);
            const complex_t hi(b.Re + c.Re, -(b.Im + c.Im));
            y[k] = lo; y[Nh - k] = hi;
            y[N - k] = complex_t(lo.Re, -lo.Im);      // = z[Nh-k], read above
            y[Nh + k] = complex_t(hi.Re, -hi.Im);     // = z[k], read above
        };
        if (fused)
        {
            if (parSplit)
            {
#pragma omp parallel for schedule(static)
                for (int k = 1; k <= Nq; ++k) fusedk(k);
            }
            else
                for (int k = 1; k <= Nq; ++k) fusedk(k);
            t3 = omp_get_wtime();
        }
        else if (parSplit)
        {
#pragma omp parallel
            {
#pragma omp for schedule(static)
                for (int k = 1; k <= Nq; ++k) splitk(k);
#pragma omp single
                t3 = omp_get_wtime();
#pragma omp for schedule(static)
                for (int k = 1; k < Nh; ++k) y[N - k] = complex_t(y[k].Re, -y[k].Im);
            }
        }
        else
        {
            for (int k = 1; k <= Nq; ++k) splitk(k);
            t3 = omp_get_wtime();
            for (int k = 1; k < Nh; ++k) y[N - k] = complex_t(y[k].Re, -y[k].Im);
        }
        t4 = omp_get_wtime();
        t.copy = t1 - t0; t.fft = t2 - t1; t.split = t3 - t2; t.mirror = t4 - t3; t.total = t4 - t0;
    };

    // check against the library
    rfft->fwd0(x, OTFFT::complex_vector{yl});
    Times dummy;
    run(false, false, dummy);
    double err = 0, mx = 0;
    for (int k = 0; k < N; ++k)
    {
        err = std::max(err, std::max(std::fabs(y[k].Re - yl[k].Re), std::fabs(y[k].Im - yl[k].Im)));
        mx = std::max(mx, std::fabs(yl[k].Re));
    }
    std::printf("N=%d threads=%d max abs diff %.3g (max |Re| %.3g)\n", N, T, err, mx);
    for (int f = 0; f < 2; ++f)
    {
        for (int k = 0; k < N; ++k) y[k] = complex_t(1e300, 1e300);
        run(f == 1, f == 1, dummy, true);
        double e2 = 0;
        for (int k = 0; k < N; ++k) e2 = std::max(e2, std::max(std::fabs(y[k].Re - yl[k].Re), std::fabs(y[k].Im - yl[k].Im)));
        std::printf("fused %s max abs diff %.3g\n", f ? "parallel" : "serial", e2);
    }

    const int NV = 7;
    const char* names[] = {"library", "serial", "par copy", "par split+mirror", "par all", "fused serial", "fused par all"};
    std::vector<std::vector<double>> tot(NV), cp(NV), ff(NV), sp(NV), mi(NV);
    const int block = 50, warm = 10;
    for (int r = 0; r < reps / block; ++r)
    {
        for (int v = 0; v < NV; ++v)
        for (int b = 0; b < block; ++b)
        {
            const bool keep = b >= warm;
            if (v == 0)
            {
                double a = omp_get_wtime();
                rfft->fwd0(x, OTFFT::complex_vector{y});
                if (keep) tot[0].push_back(omp_get_wtime() - a);
                continue;
            }
            Times t;
            run(v == 2 || v == 4 || v == 6, v == 3 || v == 4 || v == 6, t, v >= 5);
            if (!keep) continue;
            tot[v].push_back(t.total); cp[v].push_back(t.copy); ff[v].push_back(t.fft);
            sp[v].push_back(t.split); mi[v].push_back(t.mirror);
        }
    }
    std::printf("%-18s %9s %9s %9s %9s %9s  (us, medians)\n", "variant", "total", "copy", "fft", "split", "mirror");
    for (int v = 0; v < NV; ++v)
    {
        if (v == 0) std::printf("%-18s %9.1f\n", names[v], 1e6 * median(tot[v]));
        else std::printf("%-18s %9.1f %9.1f %9.1f %9.1f %9.1f\n", names[v], 1e6 * median(tot[v]), 1e6 * median(cp[v]),
                         1e6 * median(ff[v]), 1e6 * median(sp[v]), 1e6 * median(mi[v]));
    }
    return 0;
}
