#include "fft_pointwise_s.h"

template<unsigned IN_CH, unsigned OUT_CH, unsigned NFFT, unsigned NBLOCKS,
         unsigned SHIFT_MUL>
void fft_pointwise_s<IN_CH,OUT_CH,NFFT,NBLOCKS,SHIFT_MUL>::run(
    input_stream<cint16>* __restrict in_spectra,
    const cint16 (&H)[OUT_CH * IN_CH * NFFT],
    output_buffer<cint16>& __restrict out_spectra)
{
    aie::set_rounding(aie::rounding_mode::symmetric_inf);   // round half away from zero, as the model

    // accumulators persist across the channel sum; the spectrum does not
    aie::accum<cacc48, V> acc[OUT_CH * KB];
    for (unsigned i = 0; i < OUT_CH * KB; i++)
        acc[i] = aie::zeros<cacc48, V>();

    for (unsigned c = 0; c < IN_CH; c++) {
        // one channel's spectrum: NFFT cint16, read once and reused across all outputs
        aie::vector<cint16, V> xv[KB];
        for (unsigned j = 0; j < KB; j++)
            xv[j] = readincr_v<V>(in_spectra);

        for (unsigned n = 0; n < OUT_CH; n++) {
            const cint16* h = H + (n * IN_CH + c) * NFFT;
            for (unsigned j = 0; j < KB; j++)
                acc[n * KB + j] = aie::mac(acc[n * KB + j], xv[j],
                                           aie::load_v<V>(h + j * V));
        }
    }

    cint16* Y = out_spectra.data();
    for (unsigned n = 0; n < OUT_CH; n++)
        for (unsigned j = 0; j < KB; j++)
            aie::store_v(Y + n * NFFT + j * V,
                         acc[n * KB + j].template to_vector<cint16>(SHIFT_MUL));
}