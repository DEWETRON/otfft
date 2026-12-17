// Run-time overrides of the per-length algorithm tables (roadmap R1.8, decision D22).
// Internal: the public side is OTFFT::loadTuningFile and OTFFT::resetTuning in otfft.h.
#ifndef OTFFT_TUNING_H
#define OTFFT_TUNING_H

namespace OTFFT
{
    namespace Tuning
    {
        enum Backend
        {
            BACKEND_SSE2 = 0,
            BACKEND_AVX = 1,
            BACKEND_AVX2 = 2,
            BACKEND_AVX512 = 3,
            BACKEND_NEON = 4,
            BACKEND_COUNT = 5
        };

        // The lengths 2^TWOPHASE_MIN_LOG to 2^TWOPHASE_MAX_LOG are the ones the algorithm TwoPhase
        // (number 8, otfft_twophase.h, D35) exists for.
        constexpr int TWOPHASE_MIN_LOG = 16;
        constexpr int TWOPHASE_MAX_LOG = 24;

        // the NEON backend has a TwoPhase of its own (otfft_twophase_neon.h, D92), which starts at 2^15
        constexpr int twoPhaseMinLog(Backend backend) noexcept
        {
            return backend == BACKEND_NEON ? 15 : TWOPHASE_MIN_LOG;
        }

        // Algorithm number (1 to 8, as in otfft_algo.cpp) loaded for this backend, table and
        // length 2^log_N, or 0 if none: then the built-in table applies. Thread safe.
        int lookup(Backend backend, bool threaded, int log_N) noexcept;
    }
}

#endif
