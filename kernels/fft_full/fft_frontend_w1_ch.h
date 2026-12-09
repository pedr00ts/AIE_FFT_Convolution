// fft_frontend_w1_ch.h -- one channel of the I/Q input as a single full-length block.
//
// The full-convolution layers transform each input channel on its own, so w1 has one of
// these per channel (CSEL = 0 for I, 1 for Q), both reading the same input buffer. The block
// holds the channel's NSAMP samples from index SKEW = (K-1)/2, zeros elsewhere and zero
// imaginary parts: fft_frontend_w1's block 0 when one block covers the whole input
// (NFFT >= NSAMP + K - 1), and fft_frames() of model/quant_eval.py with NB = 1.
//
//   in  : NSAMP * 2 int16, interleaved [I0, Q0, I1, Q1, ...]
//   out : NFFT cint16 (ping-pong)
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned NSAMP, unsigned K, unsigned NFFT, unsigned CSEL>
class fft_frontend_w1_ch {
public:
  static constexpr unsigned SKEW = (K - 1) / 2;
  static_assert(CSEL < 2, "w1 has two channels");
  static_assert(NFFT >= NSAMP + K - 1, "one block must hold the whole linear convolution");
  static_assert(NFFT % 16 == 0, "the zero fill uses 16-sample vectors");
  void run(input_buffer<int16>& __restrict data_iq, output_buffer<cint16>& __restrict out_block);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1_ch::run); }
};
