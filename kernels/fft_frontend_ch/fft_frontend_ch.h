// Overlap-save framing of a deep layer, fed by a stream.
// A stream lets each shard read the whole layer input and keep only its CH channels, which a
// buffer connection cannot. The samples go straight into the output buffer.
//   in : stream of IN_NCHUNK * IN_CH * IN_CHUNK int16, chunked as the producer emits it
//   out: NBLOCKS * CH * NFFT cint16
// PREPEND = (K-1)/2 zeros before sample 0 (centred convolution); DISCARD = K-1 leading
// samples, dropped by fft_save_regroup.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
class fft_frontend_ch {
public:
  static constexpr unsigned L        = NFFT - (K - 1);
  static constexpr unsigned SKEW     = (K - 1) / 2;
  static constexpr unsigned IN_CHUNK = NSAMP / IN_NCHUNK;
  static_assert(NFFT < 2 * L, "a sample must fall in at most two blocks");

  void run(input_stream<int16>* __restrict data_i,
           output_buffer<cint16>& __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_ch::run); }
};