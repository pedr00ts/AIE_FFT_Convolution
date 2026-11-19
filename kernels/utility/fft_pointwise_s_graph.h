#pragma once
#include <adf.h>
#include "fft_pointwise_s.h"
using namespace adf;

// SHIFT_MUL is the SM term of the shift chain, from the layer's <layer>_fft_shifts.h.
// No default: a wrong SM gives uniform, structureless error that no per-channel or
// per-chunk breakdown will locate.
template<unsigned IN_CH, unsigned OUT_CH, unsigned NFFT, unsigned NBLOCKS,
         unsigned SHIFT_MUL>
class fft_pointwise_s_graph : public graph {
public:
  kernel kk;
  port<input> in_spectra;          // STREAM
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

    // PER-KERNEL STACK. --aie.stacksize is global, so one kernel needing a large stack
    // would force it onto every core in the design. Both paths of this kernel need more
    // than the 1024-byte global default, measured from report_stack.txt:
    //   accumulate path (w3): 3,904 B -- OUT_CH*NFFT/8 live accumulators
    //   buffered path   (w1): 4,288 B -- unrolled accumulator temporaries
    // Each gets its measured need plus ~7-11%, since the report warns alignment can add a
    // little. After a change to the kernel, compare with report_stack.txt and update these
    // numbers rather than raising the global stack.
    stack_size(kk) =
        fft_pointwise_s<IN_CH, OUT_CH, NFFT, NBLOCKS, SHIFT_MUL>::BUFFER_SPECTRUM
            ? 6144      // w1: 4,288 (C4-24), 5,856 (C3-24-K15) measured
            : 4352;     // w3: 3,904 measured
  }
};