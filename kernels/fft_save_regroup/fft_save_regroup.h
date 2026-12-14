// Overlap-save discard, bias, ReLU and block-to-channel regroup.
// The inverse transform gives [block][channel][NFFT] and the network moves [channel][time];
// the transpose needs every block, so the kernel fires once per inference.
//   in : NBLOCKS * OUT_CH * NFFT cint16, the inverse FFT output of this channel group
//   out: NCHUNK * OUT_CH * CHUNK int16, chunk-major and trimmed to NSAMP
// Per block it drops the first K-1 samples, keeps L, adds the bias and applies ReLU.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned OUT_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS,
         unsigned NCHUNK = 8, int OUT_SHIFT = 0>
class fft_save_regroup {
public:
  typedef int16 TT;
  static constexpr unsigned L       = NFFT - (K - 1);
  static constexpr unsigned DISCARD = K - 1;
  static constexpr unsigned CHUNK   = NSAMP / NCHUNK;   // samples per downstream firing
  static_assert(NSAMP % NCHUNK == 0, "NSAMP must divide evenly into NCHUNK chunks");
  static_assert(CHUNK % 16 == 0,     "CHUNK must be a multiple of the vector width");

  void run(input_buffer<cint16>& __restrict in_blocks,
           const TT (&biases)[OUT_CH],
           output_buffer<TT>& __restrict data_o);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_save_regroup::run); }
};