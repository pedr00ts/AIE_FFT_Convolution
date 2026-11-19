// fft_frontend_w1_async.h -- fft_frontend_w1 with a PER-BLOCK asynchronous output.
//
// The input is still the whole inference (the host delivers it in one piece), but the
// output is an output_async_buffer of ONE block (IN_CH*NFFT cint16) acquired and
// released NBLOCKS times per firing, in block order, so the forward FFT starts on
// block 0 while later blocks are being framed. Per block, the code is fft_frontend_w1's:
// aligned stores for interior blocks, zero-then-copy for edge blocks. Output values are
// identical to fft_frontend_w1.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned IN_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS>
class fft_frontend_w1_async {
public:
  static constexpr unsigned L    = NFFT - (K - 1);
  static constexpr unsigned SKEW = (K - 1) / 2;     // see fft_frontend_w1.h: PREPEND vs DISCARD

  void run(input_buffer<int16>&          __restrict data_iq,
           output_async_buffer<cint16>&  __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1_async::run); }
};
