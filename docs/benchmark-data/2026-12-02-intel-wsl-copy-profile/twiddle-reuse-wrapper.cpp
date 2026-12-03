#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"
#include "otfft_avx2.h"
#include "otfft_avxdif8.h"
#include "otfft_avxdif16.h"

extern "C" void FUNCTION_NAME(int log_n, int radix, OTFFT::complex_t* x, OTFFT::complex_t* y)
{
    if (radix == 8)
        OTFFT_NAMESPACE::OTFFT_AVXDIF8exp::fwd0(log_n, x, y);
    else
        OTFFT_NAMESPACE::OTFFT_AVXDIF16exp::fwd0(log_n, x, y);
}
