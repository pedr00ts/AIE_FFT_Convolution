#pragma once
#include <adf.h>
#include "fft_pointwise_s.h"
using namespace adf;

// SHIFT_MUL is the SM shift of the layer, from <layer>_fft_shifts.h. No default.
template<unsigned IN_CH, unsigned OUT_CH, unsigned NFFT, unsigned NBLOCKS,
         unsigned SHIFT_MUL>
class fft_pointwise_s_graph : public graph {
public:
  kernel kk;
  port<input> in_spectra;          // stream
  port<direction::in> hfft;
  port<output> out_spectra;

  fft_pointwise_s_graph() {
    kk = kernel::create_object<
             fft_pointwise_s<IN_CH, OUT_CH, NFFT, NBLOCKS, SHIFT_MUL>>();
    source(kk) = "fft_pointwise_s.cpp";
    runtime<ratio>(kk) = 0.6;
    repetition_count(kk) = NBLOCKS;

    connect<stream>(in_spectra, kk.in[0]);     // no dimensions() on a stream port
    connect<parameter>(hfft, async(kk.in[1]));
    connect<>(kk.out[0], out_spectra); dimensions(kk.out[0]) = { OUT_CH * NFFT };

    single_buffer(kk.in[1]);

    // Per-kernel stack, from report_stack.txt plus a margin; the global --aie.stacksize would
    // apply to every core. Update these after changing the kernel.
    stack_size(kk) =
        fft_pointwise_s<IN_CH, OUT_CH, NFFT, NBLOCKS, SHIFT_MUL>::BUFFER_SPECTRUM
            ? 6144      // w1: 4,288 B (C4-24) and 5,856 B (C3-24-K15) measured
            : 4352;     // w3: 3,904 measured
  }
};