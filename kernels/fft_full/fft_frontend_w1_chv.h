// fft_frontend_w1_chv.h -- fft_frontend_w1_ch with the sample copy vectorized.
//
// Same output as fft_frontend_w1_ch (one channel of the I/Q input as a single full-length
// block: the channel's NSAMP samples as real parts from complex index SKEW = (K-1)/2, zeros
// elsewhere), so the two are interchangeable (gen_fft_graph.py --w1-front scalar|vec).
//
// fft_frontend_w1_ch stores one sample per scalar store, ~7 cycles a sample: 6.0 us for
// NSAMP = 1,024, on the critical path of every inference (the w1 frontend cannot start before
// the whole frame is in, and the forward transform waits for it). Here each output vector of
// 8 complex samples, [re, im] x 8 = 16 int16, is ONE aligned store:
//   load 16 int16 of the interleaved input from where the vector's first sample comes from,
//   in + 2 * (8j - SKEW) + CSEL (unaligned: aie::load_unaligned_v), so that the channel's
//   values sit on the even lanes; zero the odd lanes (the imaginary parts); store at blk + 16j.
// Only whole vectors inside the signal are done this way (J0..J1); the zeros before and after
// are vector stores, and the at most 16 samples in the two partial vectors at the signal's
// edges are scalar stores. No unaligned store anywhere (fft_frontend_w1_ch's note on that).
//
//   in  : NSAMP * 2 int16, interleaved [I0, Q0, I1, Q1, ...]
//   out : NFFT cint16
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned NSAMP, unsigned K, unsigned NFFT, unsigned CSEL>
class fft_frontend_w1_chv {
public:
  static constexpr unsigned SKEW = (K - 1) / 2;
  // complex vectors j (samples 8j..8j+7) taken whole from the input: every lane a sample, and
  // the load, which reads 16 int16 from 2*(8j - SKEW) + CSEL, inside the input buffer
  static constexpr unsigned J0 = (SKEW + 7) / 8;
  static constexpr unsigned J1 = (SKEW + NSAMP - 9) / 8;
  static_assert(CSEL < 2, "w1 has two channels");
  static_assert(NFFT >= NSAMP + K - 1, "one block must hold the whole linear convolution");
  static_assert(NFFT % 8 == 0, "whole output vectors");
  static_assert(NSAMP >= 32 && J1 >= J0, "at least one whole vector inside the signal");
  void run(input_buffer<int16>& __restrict data_iq, output_buffer<cint16>& __restrict out_block);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1_chv::run); }
};
