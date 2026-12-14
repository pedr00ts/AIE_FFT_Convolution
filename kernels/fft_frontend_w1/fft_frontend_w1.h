// I/Q de-interleave, overlap-save framing and conversion to complex, for w1.
// One firing frames the whole input (repetition_count = 1).
//   in : NSAMP * IN_CH int16, interleaved [I0, Q0, I1, Q1, ...]
//   out: NBLOCKS * IN_CH * NFFT cint16
// Block b covers samples [b*L - SKEW, b*L - SKEW + NFFT), SKEW = (K-1)/2, zero outside the
// frame, as fft_frames() in model/quant_eval.py.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned IN_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS>
class fft_frontend_w1 {
public:
  static constexpr unsigned L    = NFFT - (K - 1);

  // PREPEND = (K-1)/2 zeros before sample 0, for the centred convolution of conv1d_w1.
  // DISCARD = K-1 leading samples of each inverse transform, the circular wraparound.
  static constexpr unsigned SKEW = (K - 1) / 2;

  void run(input_buffer<int16>&   __restrict data_iq,
           output_buffer<cint16>& __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1::run); }
};