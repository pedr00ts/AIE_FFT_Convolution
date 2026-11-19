#include "fft_frontend_ch_async.h"

template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
void fft_frontend_ch_async<CH,CH_OFF,IN_CH,NSAMP,K,NFFT,NBLOCKS,IN_NCHUNK>::run(
    input_stream<int16>* __restrict data_i,
    output_async_buffer<cint16>& __restrict out_blocks)
{
    constexpr unsigned VEC = 16;
    alignas(32) int16 ring[CH][RING];
    const aie::vector<int16, VEC> vz = aie::zeros<int16, VEC>();

    unsigned nb = 0;                                       // next block to emit
    for (unsigned q = 0; q < IN_NCHUNK; q++) {
        // 1. drain chunk q (all IN_CH channels, in the producer's order), keep ours
        const unsigned r0 = (q * IN_CHUNK) & MASK;         // chunk never wraps the ring
        for (unsigned c = 0; c < IN_CH; c++) {
            const bool mine = (c >= CH_OFF) && (c < CH_OFF + CH);
            if (!mine) {
                for (unsigned j = 0; j < IN_CHUNK; j += VEC) (void)readincr_v<VEC>(data_i);
                continue;
            }
            int16* dst = &ring[c - CH_OFF][r0];
            for (unsigned j = 0; j < IN_CHUNK; j += VEC)
                aie::store_v(dst + j, readincr_v<VEC>(data_i));
        }

        // 2. emit every block whose samples have now all arrived
        const int have = (int)((q + 1) * IN_CHUNK);        // samples [0, have) received
        while (nb < NBLOCKS) {
            const int base = (int)(nb * L) - (int)SKEW;    // sample at index 0 of block nb
            const int end  = base + (int)NFFT;
            const int need = (end < (int)NSAMP) ? end : (int)NSAMP;
            if (need > have) break;

            out_blocks.acquire();
            int16* out = reinterpret_cast<int16*>(out_blocks.data());
            for (unsigned i = 0; i < CH * NFFT * 2; i += VEC)        // pads + imag = 0
                aie::store_v(out + i, vz);
            const int lo = (base < 0) ? -base : 0;
            const int hi = (end > (int)NSAMP) ? (int)NSAMP - base : (int)NFFT;
            for (unsigned lc = 0; lc < CH; lc++) {
                int16* d = out + lc * NFFT * 2;
                const int16* r = ring[lc];
                for (int k = lo; k < hi; k++)
                    d[2 * k] = r[(unsigned)(base + k) & MASK];       // .real only
            }
            out_blocks.release();
            nb++;
        }
    }
}
