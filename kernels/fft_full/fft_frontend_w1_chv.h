// fft_frontend_w1_ch with vector stores (gen_fft_graph.py --w1-front vec), same output.
// Each output vector of 8 complex samples is one aligned store, loaded from the interleaved
// input so that the channel's samples fall on the even lanes. Only the two partial vectors
// at the edges use scalar stores.
//   in : NSAMP * 2 int16, interleaved [I0, Q0, I1, Q1, ...]
//   out: NFFT cint16
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned NSAMP, unsigned K, unsigned NFFT, unsigned CSEL>
class fft_frontend_w1_chv {
public:
  static constexpr unsigned SKEW = (K - 1) / 2;
  // Vectors j taken whole from the input (samples 8j .. 8j+7)
  static constexpr unsigned J0 = (SKEW + 7) / 8;
  static constexpr unsigned J1 = (SKEW + NSAMP - 9) / 8;
  static_assert(CSEL < 2, "w1 has two channels");
  static_assert(NFFT >= NSAMP + K - 1, "one block must hold the whole linear convolution");
  static_assert(NFFT % 8 == 0, "whole output vectors");
  static_assert(NSAMP >= 32 && J1 >= J0, "at least one whole vector inside the signal");
  void run(input_buffer<int16>& __restrict data_iq, output_buffer<cint16>& __restrict out_block);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_w1_chv::run); }
};
