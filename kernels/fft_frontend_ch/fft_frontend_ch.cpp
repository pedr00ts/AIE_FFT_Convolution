#include "fft_frontend_ch.h"

template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
void fft_frontend_ch<CH,CH_OFF,IN_CH,NSAMP,K,NFFT,NBLOCKS,IN_NCHUNK>::run(
    input_stream<int16>* __restrict data_i,
    output_buffer<cint16>& __restrict out_blocks)
{
    constexpr unsigned VEC = 16;
    int16* out = reinterpret_cast<int16*>(out_blocks.data());

    // 1. Zero the output: this sets every edge pad and imaginary part.
    const aie::vector<int16, VEC> vz = aie::zeros<int16, VEC>();
    for (unsigned i = 0; i < NBLOCKS * CH * NFFT * 2; i += VEC)
        aie::store_v(out + i, vz);

    // 2. Drain the stream and frame this shard's channels into their blocks. Each run of
    // IN_CHUNK samples lands in each overlapping block as one contiguous segment, so the block
    // range is computed once per chunk instead of dividing per sample (the AIE has no divider).
    alignas(32) int16 seg[IN_CHUNK];

    for (unsigned ch = 0; ch < IN_NCHUNK; ch++) {
        const int T0 = (int)(ch * IN_CHUNK);
        // Blocks whose window overlaps [T0, T0 + IN_CHUNK)
        const int num = T0 + (int)SKEW - (int)NFFT + 1;
        const int b_first = (num <= 0) ? 0 : (num + (int)L - 1) / (int)L;
        int b_last = (T0 + (int)IN_CHUNK - 1 + (int)SKEW) / (int)L;
        if (b_last > (int)NBLOCKS - 1) b_last = (int)NBLOCKS - 1;

        for (unsigned c = 0; c < IN_CH; c++) {
            const bool mine = (c >= CH_OFF) && (c < CH_OFF + CH);
            if (!mine) {                                   // consume, discard
                for (unsigned j = 0; j < IN_CHUNK; j += VEC) (void)readincr_v<VEC>(data_i);
                continue;
            }
            const unsigned lc = c - CH_OFF;
            for (unsigned j = 0; j < IN_CHUNK; j += VEC)
                aie::store_v(seg + j, readincr_v<VEC>(data_i));

            for (int b = b_first; b <= b_last; b++) {
                const int base = b * (int)L - (int)SKEW;   // sample at index 0 of block b
                const int s = (T0 > base) ? T0 : base;
                const int e0 = T0 + (int)IN_CHUNK, e1 = base + (int)NFFT;
                const int e = (e0 < e1) ? e0 : e1;
                int16* dst = out + ((b * (int)CH + (int)lc) * (int)NFFT + (s - base)) * 2;
                const int16* src = seg + (s - T0);
                for (int k = 0; k < e - s; k++)
                    dst[2 * k] = src[k];                  // .real only; .imag already 0
            }
        }
    }
}