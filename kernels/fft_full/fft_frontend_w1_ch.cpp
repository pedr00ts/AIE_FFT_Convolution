#include "fft_frontend_w1_ch.h"

template<unsigned NSAMP, unsigned K, unsigned NFFT, unsigned CSEL>
void fft_frontend_w1_ch<NSAMP, K, NFFT, CSEL>::run(input_buffer<int16>& __restrict data_iq,
                                                  output_buffer<cint16>& __restrict out_block)
{
    constexpr unsigned VEC = 16;
    const int16* in = data_iq.data();
    int16* blk = reinterpret_cast<int16*>(out_block.data());
    const aie::vector<int16, VEC> vz = aie::zeros<int16, VEC>();

    // Zeros before and after the samples, and in every imaginary part
    for (unsigned i = 0; i < 2 * NFFT; i += VEC)
        chess_prepare_for_pipelining
    {
        aie::store_v(blk + i, vz);
    }

    // The samples as real parts from complex index SKEW, one scalar store each: SKEW is odd, and
    // an unaligned vector store gave different results on the AI Engine and in x86sim.
    int16* dst = blk + 2 * SKEW;
    for (unsigned t = 0; t < NSAMP; t++)
        chess_prepare_for_pipelining
    {
        dst[2 * t] = in[2 * t + CSEL];
    }
}
