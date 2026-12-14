// fft_frontend_w1 with a per-block asynchronous output.
// The input is still the whole inference, but each block is released as soon as it is
// framed, so the forward FFT starts on block 0 while later blocks are framed. The outputs
// equal those of fft_frontend_w1.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned IN_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS>
class fft_frontend_w1_async {
public:
  static constexpr unsigned L    = NFFT - (K - 1);
  static constexpr unsigned SKEW = (K - 1) / 2;     // see fft_frontend_w1.h

  void run(input_buffer<int16>&          __restrict data_iq,
           output_async_buffer<cint16>&  __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1_async::run); }
};
