// fft_frontend_w1.h -- I/Q de-interleave + overlap-save framing + real->complex.
//
// w1's input is the raw IQ stream, INTERLEAVED as [I0,Q0,I1,Q1,...] int16 -- the same
// layout conv1d_w1 reads with ptr_in[2*i] / ptr_in[2*i+1]. The FFT path needs it as two
// separate real channels, framed into overlap-save blocks and widened to cint16.
//
// One firing produces every block (repetition_count = 1). The transpose from interleaved
// time-major to block/channel-major cannot stream, and at w1's size it does not need to:
//   in  : NSAMP * IN_CH int16   = 4 KB
//   out : NBLOCKS * IN_CH * NFFT cint16 = 9 KB
//
// Block b covers input samples [b*L - SKEW, b*L - SKEW + NFFT), SKEW = (K-1)/2, zero-filled
// outside [0, NSAMP). With the K-1 samples that overlap-save discards from each inverse
// transform, this gives the centred convolution conv1d_w1 computes; fft_frames() in
// model/quant_eval.py frames the integer model the same way.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned IN_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS>
class fft_frontend_w1 {
public:
  static constexpr unsigned L    = NFFT - (K - 1);

  // PREPEND and DISCARD are DIFFERENT and easy to conflate:
  //   PREPEND = (K-1)/2  zeros before sample 0, because conv1d_w1 computes a CENTRED
  //                      correlation, out[j] = sum_t w[t]*x[j+t-(K-1)/2]
  //   DISCARD = K-1      leading samples of each inverse transform, the circular
  //                      wraparound that overlap-save throws away
  // The pair was found by exhaustive search against the direct convolution.
  static constexpr unsigned SKEW = (K - 1) / 2;

  void run(input_buffer<int16>&   __restrict data_iq,
           output_buffer<cint16>& __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1::run); }
};