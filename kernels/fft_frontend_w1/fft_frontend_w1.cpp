#include "fft_frontend_w1.h"

// I/Q de-interleave + overlap-save framing, with aligned stores wherever possible.
//
//   * INTERIOR blocks (all NFFT samples inside [0, NSAMP), i.e. every block but the first
//     and the last one or two) are written with ALIGNED stores only: the destination of
//     block b, channel c, sample group i is out + ((b*IN_CH + c)*NFFT + i)*2, a multiple
//     of 32 int16. They are fully overwritten (real from the input, imag zero via the zip),
//     so they need no pre-zeroing.
//   * One load pair + one unzip feeds BOTH channels.
//   * EDGE blocks, 2-3 of them, are zeroed and then the valid span is copied with
//     unaligned stores.
// An unaligned vector store costs ~119 cycles here, against 1-2 for an aligned one; framing
// every block with unaligned stores took 37.6 us per inference on C3-24-K15.

template<unsigned IN_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS>
void fft_frontend_w1<IN_CH, NSAMP, K, NFFT, NBLOCKS>::run(
    input_buffer<int16>&   __restrict data_iq,
    output_buffer<cint16>& __restrict out_blocks)
{
    static_assert(IN_CH == 2, "w1 frontend: interleaved I/Q input, two channels");
    static_assert(NFFT % 16 == 0, "NFFT must be a multiple of the 16-sample vector");
    constexpr unsigned VEC = 16;
    const int16* in_ptr  = data_iq.data();
    int16*       out_i16 = reinterpret_cast<int16*>(out_blocks.data());
    const aie::vector<int16, VEC> vz = aie::zeros<int16, VEC>();

    // interior blocks: base(b) = b*L - SKEW >= 0  and  base(b) + NFFT <= NSAMP
    constexpr int B_LO = ((int)SKEW + (int)L - 1) / (int)L;
    constexpr int B_HI_RAW = ((int)NSAMP - (int)NFFT + (int)SKEW) / (int)L;
    constexpr int B_HI = (B_HI_RAW > (int)NBLOCKS - 1) ? (int)NBLOCKS - 1 : B_HI_RAW;

    // ---- interior: aligned stores, one load pair per 16 samples for both channels ----
    for (int b = B_LO; b <= B_HI; b++)
        chess_loop_range(1,)
    {
        const int16* src = in_ptr + (unsigned)(b * (int)L - (int)SKEW) * IN_CH;
        int16* d0 = out_i16 + (unsigned)b * IN_CH * NFFT * 2;    // channel 0 (I)
        int16* d1 = d0 + NFFT * 2;                               // channel 1 (Q)
        for (unsigned i = 0; i < NFFT; i += VEC)
            chess_prepare_for_pipelining
        {
            auto a  = aie::load_unaligned_v<VEC>(src + 2 * i);       // 16 interleaved int16
            auto a2 = aie::load_unaligned_v<VEC>(src + 2 * i + VEC); // next 16
            auto u  = aie::interleave_unzip(a, a2, 1);               // first = I, second = Q
            auto zi = aie::interleave_zip(u.first,  vz, 1);          // {I,0, I,0, ...}
            auto zq = aie::interleave_zip(u.second, vz, 1);
            aie::store_v(d0 + 2 * i,       zi.first);
            aie::store_v(d0 + 2 * i + VEC, zi.second);
            aie::store_v(d1 + 2 * i,       zq.first);
            aie::store_v(d1 + 2 * i + VEC, zq.second);
        }
    }

    // ---- edge blocks: zero, then copy the valid span ----
    for (unsigned b = 0; b < NBLOCKS; b++) {
        if ((int)b >= B_LO && (int)b <= B_HI) continue;
        int16* blk = out_i16 + b * IN_CH * NFFT * 2;
        for (unsigned i = 0; i < IN_CH * NFFT * 2; i += VEC)
            aie::store_v(blk + i, vz);

        const int base = (int)(b * L) - (int)SKEW;
        const unsigned lo = (base < 0) ? (unsigned)(-base) : 0u;
        unsigned hi = NFFT;
        if (base + (int)NFFT > (int)NSAMP)
            hi = (base >= (int)NSAMP) ? 0u : (unsigned)((int)NSAMP - base);
        if (hi <= lo) continue;

        for (unsigned c = 0; c < IN_CH; c++) {
            int16* dst = blk + c * NFFT * 2;
            unsigned i = lo;
            for (; i + VEC <= hi; i += VEC) {
                const int16* src = in_ptr + (unsigned)(base + (int)i) * IN_CH;
                auto a  = aie::load_unaligned_v<VEC>(src);
                auto a2 = aie::load_unaligned_v<VEC>(src + VEC);
                auto u  = aie::interleave_unzip(a, a2, 1);
                auto real = (c == 0) ? u.first : u.second;
                auto z = aie::interleave_zip(real, vz, 1);
                aie::store_unaligned_v(dst + 2 * i,       z.first);
                aie::store_unaligned_v(dst + 2 * i + VEC, z.second);
            }
            for (; i < hi; i++) {
                dst[2 * i]     = in_ptr[(unsigned)(base + (int)i) * IN_CH + c];
                dst[2 * i + 1] = 0;
            }
        }
    }
}