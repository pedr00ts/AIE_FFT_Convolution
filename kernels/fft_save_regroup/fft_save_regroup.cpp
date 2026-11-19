#include "fft_save_regroup.h"

// Vectorised discard + bias/ReLU + block-to-channel regroup.
//
// The obstacle to vectorising it is alignment: output writes land at dst + c*NSAMP + b*L,
// and b*L elements is b*116 bytes -- never a multiple of 32, because L = NFFT-K+1 is never a
// multiple of 16. An unaligned store costs ~119 cycles on the AIE, so a plain vectorisation
// would turn 4,176 scalar writes into ~800 expensive ones. (The scalar loop takes 14.9
// cycles per element.)
//
// Instead this iterates over ALIGNED OUTPUT VECTORS and gathers each from whichever
// source block(s) overlap it. Output vector m covers samples [16m, 16m+16); since
// L > 16, that spans at most two consecutive blocks. Each is assembled with two
// unaligned LOADS (cheap: ~6 cycles over aligned) and one aligned store.
//
// Real parts are extracted with interleave_unzip.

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

    // 16 consecutive samples of block b, channel c, starting at offset o within the
    // block's valid region (i.e. after the DISCARD wraparound samples).
    auto load16 = [&](unsigned b, unsigned c, unsigned o) {
        const int16* p = in_i16 + 2 * ((b * OUT_CH + c) * NFFT + DISCARD + o);
        auto lo = aie::load_unaligned_v<VEC>(p);
        auto hi = aie::load_unaligned_v<VEC>(p + VEC);
        return aie::interleave_unzip(lo, hi, 1).first;      // real parts
    };

    for (unsigned c = 0; c < OUT_CH; c++) {
        const aie::vector<TT, VEC> vbias = aie::broadcast<TT, VEC>(biases[c]);
        const aie::vector<TT, VEC> vzero = aie::zeros<TT, VEC>();

        // b0 and o0 advance by a fixed step, so they are tracked incrementally.
        // Computing b0 = s / L would cost an integer division per vector -- L = 58 is not
        // a power of two, and the AIE has no divider: 9,216 cycles, 20% of the kernel.
        unsigned b0 = 0, o0 = 0;

        for (unsigned m = 0; m * VEC < NSAMP; m++) {
            const unsigned n0 = (L - o0 < VEC) ? (L - o0) : VEC;   // taken from b0

            aie::vector<TT, VEC> v = load16(b0, c, o0);

            if (n0 < VEC && b0 + 1 < NBLOCKS) {
                // Straddles a block boundary: lanes [0,n0) come from b0, [n0,VEC) from
                // b0+1. Merging at an arbitrary lane needs a shift of the second vector,
                // and the AIE shuffle variants that do it are easy to get subtly wrong --
                // so the merge is scalar. It only affects the straddling vectors: 15 of
                // 64 per channel.
                aie::vector<TT, VEC> nxt = load16(b0 + 1, c, 0);
                for (unsigned k = n0; k < VEC; k++)
                    v.set(nxt.get(k - n0), k);
            }

            v = aie::add(v, vbias);                          // OUT_SHIFT is 0 here
            // chunk-major destination: sample m*VEC belongs to chunk (m*VEC)/CHUNK at
            // offset (m*VEC)%CHUNK. CHUNK is a power-of-two multiple of VEC, so this is
            // a shift and a mask -- no division, unlike the block cursor above.
            const unsigned smp = m * VEC;
            const unsigned ch  = smp / CHUNK;
            const unsigned off = smp - ch * CHUNK;
            aie::store_v(out + (ch * OUT_CH + c) * CHUNK + off,
                         aie::max(v, vzero));                       // ALIGNED store

            // advance the block cursor: o0 += VEC, carrying into b0 when it passes L
            o0 += VEC;
            while (o0 >= L) { o0 -= L; b0++; }
        }
    }
}