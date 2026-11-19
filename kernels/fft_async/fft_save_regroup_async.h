// fft_save_regroup_async.h -- fft_save_regroup with per-block input and per-chunk output.
//
// fft_save_regroup takes all NBLOCKS of the inference in one input window and writes all
// NCHUNK output chunks into one output window, so nothing leaves it until the last
// inverse FFT has finished, and the w1 instance's 18 KB input cannot be double-buffered.
// Here both data ports are asynchronous:
//   in  : input_async_buffer  of ONE block  (OUT_CH*NFFT cint16), NBLOCKS acquires/firing
//   out : output_async_buffer of ONE chunk  (OUT_CH*CHUNK int16, [c][CHUNK]), NCHUNK acquires
// The kernel walks the output in time order (16-sample vectors, all channels), holding one
// input block and one output chunk at a time, and releases each as soon as it is done.
// A vector that straddles two blocks takes its first lanes from the last 16 samples of the
// held block before that block is released (no load past the block's end), and the rest
// from the next block. Each chunk is released when its last vector is stored, which can
// be part-way through a block (L is never a multiple of 128).
//
// Output values are IDENTICAL to fft_save_regroup: same discard, bias, ReLU, same
// chunk-major layout; the downstream concat sees the same [OUT_CH][CHUNK] per firing.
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
