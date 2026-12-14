// fft_frontend_ch with a per-block asynchronous output.
// The kernel fires once per inference, as fft_frontend_ch, but releases each block as soon
// as its samples have arrived, so the forward FFT starts before the input is complete. The
// samples are kept in a per-channel ring on the stack, a power of two of at least
// NFFT + IN_CHUNK - 1 samples. The outputs equal those of fft_frontend_ch.
//   in : stream of IN_NCHUNK * IN_CH * IN_CHUNK int16, chunk-major
//   out: NBLOCKS acquires per firing of CH * NFFT cint16
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

// Smallest power of two >= v, at least 16 (at namespace scope, so the class constants can use it).
constexpr unsigned fft_async_p2(unsigned v, unsigned p = 16) { return p >= v ? p : fft_async_p2(v, 2 * p); }

template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
class fft_frontend_ch_async {
public:
  static constexpr unsigned L        = NFFT - (K - 1);
  static constexpr unsigned SKEW     = (K - 1) / 2;
  static constexpr unsigned IN_CHUNK = NSAMP / IN_NCHUNK;
  static constexpr unsigned RING     = fft_async_p2(NFFT + IN_CHUNK - 1);   // samples per channel
  static constexpr unsigned MASK     = RING - 1;
  static constexpr unsigned RING_BYTES = CH * RING * 2;
  static_assert(NSAMP % IN_NCHUNK == 0 && IN_CHUNK % 16 == 0, "16-aligned input chunks");
  static_assert((IN_CHUNK & (IN_CHUNK - 1)) == 0, "input chunk must be a power of two");
  static_assert(NBLOCKS * L >= NSAMP, "blocks must cover the signal");
  static_assert(CH_OFF + CH <= IN_CH, "channel slice outside the input");

  void run(input_stream<int16>* __restrict data_i,
           output_async_buffer<cint16>& __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_ch_async::run); }
};