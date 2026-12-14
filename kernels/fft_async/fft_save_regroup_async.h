// fft_save_regroup with per-block input and per-chunk output.
// Both data ports are asynchronous: each block is released once used and each chunk once
// written, so the 18 KB input of w1 is never held at once.
//   in : one block (OUT_CH * NFFT cint16), NBLOCKS acquires per firing
//   out: one chunk (OUT_CH * CHUNK int16, [c][CHUNK]), NCHUNK acquires per firing
// The outputs equal those of fft_save_regroup.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned OUT_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS,
         unsigned NCHUNK = 8, int OUT_SHIFT = 0>
class fft_save_regroup_async {
public:
  typedef int16 TT;
  static constexpr unsigned L       = NFFT - (K - 1);
  static constexpr unsigned DISCARD = K - 1;
  static constexpr unsigned CHUNK   = NSAMP / NCHUNK;
  static_assert(NSAMP % NCHUNK == 0, "NSAMP must divide evenly into NCHUNK chunks");
  static_assert(CHUNK % 16 == 0,     "CHUNK must be a multiple of the vector width");
  static_assert(L > 16,              "an output vector must span at most two blocks");
  static_assert(NBLOCKS * L >= NSAMP, "blocks must cover the output");

  void run(input_async_buffer<cint16>& __restrict in_blocks,
           const TT (&biases)[OUT_CH],
           output_async_buffer<TT>&    __restrict data_o);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_save_regroup_async::run); }
};
