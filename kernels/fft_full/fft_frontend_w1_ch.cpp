#include "fft_frontend_w1_ch.h"

template<unsigned NSAMP, unsigned K, unsigned NFFT, unsigned CSEL>
void fft_frontend_w1_ch<NSAMP, K, NFFT, CSEL>::run(input_buffer<int16>& __restrict data_iq,
                                                  output_buffer<cint16>& __restrict out_block)
{
    constexpr unsigned VEC = 16;
    const int16* in = data_iq.data();
    int16* blk = reinterpret_cast<int16*>(out_block.data());
    const aie::vector<int16, VEC> vz = aie::zeros<int16, VEC>();

    // zeros before the samples, after them, and in every imaginary part
    for (unsigned i = 0; i < 2 * NFFT; i += VEC)
        chess_prepare_for_pipelining
    {
        aie::store_v(blk + i, vz);
    }

    // The samples, real parts only, from complex index SKEW: one scalar store per sample, as the
    // other frontends do. SKEW is odd for every K used, so vector stores would be unaligned; the
    // first version stored 16 samples at a time with aie::store_unaligned_v, the only unaligned
    // vector store in the design, and its AI Engine results differed from the x86 simulation.
    int16* dst = blk + 2 * SKEW;
    for (unsigned t = 0; t < NSAMP; t++)
        chess_prepare_for_pipelining
    {
        dst[2 * t] = in[2 * t + CSEL];
    }
}
