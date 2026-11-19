// fft_save_regroup.h -- overlap-save discard + bias/ReLU + block-to-channel regroup.
//
// This is the stage that reconciles the FFT layer with the rest of the network. The
// inverse transform emits [block][channel][NFFT]; every downstream kernel wants
// [channel][time]. Converting between them is a transpose, so all NBLOCKS must be
// resident -- which is why this kernel takes them in ONE firing (repetition_count = 1)
// and why it can only cover a few channels at a time.
//
//   in  : NBLOCKS * OUT_CH * NFFT  cint16   (inverse FFT output for THIS channel group)
//   out : NCHUNK * OUT_CH * CHUNK  int16    (CHUNK-MAJOR, trimmed to NSAMP)
//
// OUTPUT ORDER IS CHUNK-MAJOR, not channel-major, and that is deliberate. The rest of the
// network moves time-chunked blocks of [channels][chunk]: w1 emits [24][128] per firing,
// w2 consumes it, w3 takes [24][128]. Emitting [OUT_CH][NSAMP] instead would force a
// transpose of the whole layer output downstream. Since this kernel already holds every block, writing
// chunk-major costs nothing -- it is the same values, the same buffer, a different index.
// An N-way concat with repetition_count = NCHUNK then reassembles [channels][CHUNK] per firing.
//
// Per block it drops the first K-1 samples (circular wraparound), keeps L, adds the bias
// and applies ReLU, writing to out[c][b*L + i]. Overlap-save overshoots -- NBLOCKS*L is
// larger than NSAMP because L = NFFT-K+1 never divides a power of two -- so the tail is
// trimmed here rather than propagating padding through the network.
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