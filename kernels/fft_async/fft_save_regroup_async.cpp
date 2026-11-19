#include "fft_save_regroup_async.h"

template<unsigned OUT_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS,
         unsigned NCHUNK, int OUT_SHIFT>
void fft_save_regroup_async<OUT_CH, NSAMP, K, NFFT, NBLOCKS, NCHUNK, OUT_SHIFT>::run(
    input_async_buffer<cint16>& __restrict in_blocks,
    const TT (&biases)[OUT_CH],
    output_async_buffer<TT>&    __restrict data_o)
{
    constexpr unsigned VEC = 16;

    // 16 consecutive samples of channel c of the held block, from offset o of its valid
    // region (after the DISCARD wraparound samples). o + 16 <= L: never past the block.
    // An unaligned load fetches the two aligned 256-bit words from align_down(p, 32), even when
    // p is aligned. The last vector of the last channel ends exactly at the end of the block and
    // is aligned there, so an unaligned load would read 32 bytes past the block. Where the block
    // ends at the end of a tile's data memory, those bytes are outside the core's address space:
    // an access error on the board, a permanent memory stall in aiesim. Aligned addresses
    // therefore use aligned loads; a misaligned load never reaches past the block's end.
    auto load16 = [](const int16* blk, unsigned c, unsigned o) {
        const unsigned e = 2 * (c * NFFT + DISCARD + o);    // int16 offset in the block
        const int16* p = blk + e;
        aie::vector<int16, VEC> lo, hi;
        if ((e & (VEC - 1)) == 0) {                         // 32-byte aligned
            lo = aie::load_v<VEC>(p);
            hi = aie::load_v<VEC>(p + VEC);
        } else {
            lo = aie::load_unaligned_v<VEC>(p);
            hi = aie::load_unaligned_v<VEC>(p + VEC);
        }
        return aie::interleave_unzip(lo, hi, 1).first;      // real parts
    };

    aie::vector<TT, VEC> vbias[OUT_CH];
    for (unsigned c = 0; c < OUT_CH; c++) vbias[c] = aie::broadcast<TT, VEC>(biases[c]);
    const aie::vector<TT, VEC> vzero = aie::zeros<TT, VEC>();

    in_blocks.acquire();
    const int16* blk = reinterpret_cast<const int16*>(in_blocks.data());
    unsigned held = 0;                                   // block index currently held
    data_o.acquire();
    TT* out = data_o.data();
    unsigned q = 0;                                      // output chunk currently held

    unsigned b0 = 0, o0 = 0;                             // block cursor (b0 == held)
    for (unsigned m = 0; m * VEC < NSAMP; m++) {
        const unsigned smp = m * VEC;
        const unsigned ch  = smp / CHUNK;                // power of two: a shift
        const unsigned off = smp - ch * CHUNK;
        if (ch != q) { data_o.release(); data_o.acquire(); out = data_o.data(); q = ch; }

        const unsigned n0 = (L - o0 < VEC) ? (L - o0) : VEC;   // lanes from block b0
        if (n0 < VEC) {
            // straddle: lanes [0,n0) are the last n0 samples of b0, [n0,VEC) the first of b0+1
            aie::vector<TT, VEC> v[OUT_CH];
            for (unsigned c = 0; c < OUT_CH; c++) {
                aie::vector<TT, VEC> t = load16(blk, c, L - VEC);
                v[c] = vzero;
                for (unsigned k = 0; k < n0; k++) v[c].set(t.get(VEC - n0 + k), k);
            }
            in_blocks.release(); in_blocks.acquire();
            blk = reinterpret_cast<const int16*>(in_blocks.data());
            held++;
            for (unsigned c = 0; c < OUT_CH; c++) {
                aie::vector<TT, VEC> nxt = load16(blk, c, 0);
                for (unsigned k = n0; k < VEC; k++) v[c].set(nxt.get(k - n0), k);
                aie::store_v(out + c * CHUNK + off,
                             aie::max(aie::add(v[c], vbias[c]), vzero));   // ALIGNED store
            }
        } else {
            for (unsigned c = 0; c < OUT_CH; c++) {
                aie::vector<TT, VEC> v = load16(blk, c, o0);
                aie::store_v(out + c * CHUNK + off,
                             aie::max(aie::add(v, vbias[c]), vzero));      // ALIGNED store
            }
        }

        o0 += VEC;
        while (o0 >= L) { o0 -= L; b0++; }
        // a vector that ended exactly on a block boundary moves the cursor without a
        // straddle: hand the finished block back and take the next one
        if (b0 > held && held + 1 < NBLOCKS) {
            in_blocks.release(); in_blocks.acquire();
            blk = reinterpret_cast<const int16*>(in_blocks.data());
            held++;
        }
    }
    data_o.release();
    in_blocks.release();
    for (unsigned b = held + 1; b < NBLOCKS; b++) { in_blocks.acquire(); in_blocks.release(); }
}
