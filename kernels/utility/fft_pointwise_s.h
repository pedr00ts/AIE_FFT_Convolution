// Pointwise complex multiply-accumulate with a streamed input spectrum.
// A stream multicast reaches every output shard without the placement constraints of a
// shared buffer. A stream is read once and in order, so the sum over input channels is the
// outer loop and only OUT_CH * NFFT accumulators persist. When IN_CH * NFFT is small (w1),
// the spectrum is buffered instead and the sum is the inner loop, with one accumulator.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned IN_CH, unsigned OUT_CH, unsigned NFFT, unsigned NBLOCKS,
         unsigned SHIFT_MUL>
class fft_pointwise_s {
public:
  static constexpr unsigned V  = 8;            // cint16 lanes
  static constexpr unsigned KB = NFFT / V;     // vectors per channel spectrum
  // Buffer the whole spectrum when it is at most 1 KB (w1: 2 x 64 cint16)
  static constexpr bool BUFFER_SPECTRUM = (IN_CH * NFFT <= 256);

private:
  // The buffered spectrum is a member, not a local array: as a local it needed a 6 KB stack,
  // and --aie.stacksize applies to every core.
  alignas(32) cint16 xs_buf[BUFFER_SPECTRUM ? IN_CH * NFFT : 8];

public:
  static_assert(NFFT % V == 0, "NFFT must be a multiple of the cint16 vector width");

  void run(input_stream<cint16>* __restrict in_spectra,
           const cint16 (&H)[OUT_CH * IN_CH * NFFT],
           output_buffer<cint16>& __restrict out_spectra);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_pointwise_s::run); }
};