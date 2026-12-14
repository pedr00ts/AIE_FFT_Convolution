#include "fft_save_regroup.h"

// Discard, bias, ReLU and block-to-channel regroup, vectorised.
// Output writes at b*L are never 32-byte aligned, so the kernel iterates over aligned output
// vectors and gathers each from the one or two blocks that overlap it, with unaligned loads
// and one aligned store.

template<unsigned OUT_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS,
         unsigned NCHUNK, int OUT_SHIFT>
void fft_save_regroup<OUT_CH, NSAMP, K, NFFT, NBLOCKS, NCHUNK, OUT_SHIFT>::run(
    input_buffer<cint16>& __restrict in_blocks,
    const TT (&biases)[OUT_CH],
    output_buffer<TT>& __restrict data_o)
{
    constexpr unsigned VEC = 16;
    static_assert(L > VEC, "an output vector must span at most two blocks");

    const int16* in_i16 = reinterpret_cast<const int16*>(in_blocks.data());
    TT*          out    = data_o.data();

    // 16 consecutive samples of block b, channel c, from offset o of its valid region
    auto load16 = [&](unsigned b, unsigned c, unsigned o) {
        const int16* p = in_i16 + 2 * ((b * OUT_CH + c) * NFFT + DISCARD + o);
        auto lo = aie::load_unaligned_v<VEC>(p);
        auto hi = aie::load_unaligned_v<VEC>(p + VEC);
        return aie::interleave_unzip(lo, hi, 1).first;      // real parts
    };

    for (unsigned c = 0; c < OUT_CH; c++) {
        const aie::vector<TT, VEC> vbias = aie::broadcast<TT, VEC>(biases[c]);
        const aie::vector<TT, VEC> vzero = aie::zeros<TT, VEC>();

        // b0 and o0 advance by a fixed step, tracked incrementally instead of dividing by L.
        unsigned b0 = 0, o0 = 0;

        for (unsigned m = 0; m * VEC < NSAMP; m++) {
            const unsigned n0 = (L - o0 < VEC) ? (L - o0) : VEC;   // taken from b0

            aie::vector<TT, VEC> v = load16(b0, c, o0);

            if (n0 < VEC && b0 + 1 < NBLOCKS) {
                // Straddles a block boundary: lanes [0, n0) from b0 and [n0, VEC) from b0 + 1, merged with
                // scalar copies.
                aie::vector<TT, VEC> nxt = load16(b0 + 1, c, 0);
                for (unsigned k = n0; k < VEC; k++)
                    v.set(nxt.get(k - n0), k);
            }

            v = aie::add(v, vbias);                          // OUT_SHIFT is 0 here
            // Chunk-major destination; CHUNK is a power-of-two multiple of VEC, so this is a shift and a mask.
            const unsigned smp = m * VEC;
            const unsigned ch  = smp / CHUNK;
            const unsigned off = smp - ch * CHUNK;
            aie::store_v(out + (ch * OUT_CH + c) * CHUNK + off,
                         aie::max(v, vzero));                       // aligned store

            // Advance the block cursor
            o0 += VEC;
            while (o0 >= L) { o0 -= L; b0++; }
        }
    }
}