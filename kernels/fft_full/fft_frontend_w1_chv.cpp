#include "fft_frontend_w1_chv.h"

template<unsigned NSAMP, unsigned K, unsigned NFFT, unsigned CSEL>
void fft_frontend_w1_chv<NSAMP, K, NFFT, CSEL>::run(input_buffer<int16>& __restrict data_iq,
                                                   output_buffer<cint16>& __restrict out_block)
{
    constexpr unsigned VEC = 16;                 // int16 lanes: 8 complex samples
    constexpr unsigned NV = NFFT / 8;            // output vectors
    const int16* in = data_iq.data();
    int16* blk = reinterpret_cast<int16*>(out_block.data());
    const aie::vector<int16, VEC> vz = aie::zeros<int16, VEC>();

    // Zeros before J0 and after J1
    for (unsigned j = 0; j < J0; j++)
        aie::store_v(blk + VEC * j, vz);
    for (unsigned j = J1 + 1; j < NV; j++)
        chess_prepare_for_pipelining
    {
        aie::store_v(blk + VEC * j, vz);
    }

    // Whole vectors: the samples on the even (real) lanes, zeros on the odd lanes
    const aie::mask<VEC> imag = aie::mask<VEC>::from_uint32(0xAAAAu);
    const int16* src = in + VEC * J0 - 2 * SKEW + CSEL;
    for (unsigned j = J0; j <= J1; j++)
        chess_prepare_for_pipelining
    {
        const aie::vector<int16, VEC> v = aie::load_unaligned_v<VEC>(src);
        aie::store_v(blk + VEC * j, aie::select(v, vz, imag));   // lane i: imag[i] ? 0 : v[i]
        src += VEC;
    }

    // The samples of the two partial vectors at the edges
    for (unsigned k = SKEW; k < 8 * J0; k++)
        blk[2 * k] = in[2 * (k - SKEW) + CSEL];
    for (unsigned k = 8 * (J1 + 1); k < SKEW + NSAMP; k++)
        blk[2 * k] = in[2 * (k - SKEW) + CSEL];
}
