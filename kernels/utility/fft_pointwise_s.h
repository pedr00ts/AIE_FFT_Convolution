// fft_pointwise_s.h -- pointwise complex MAC with a STREAMED input spectrum.
//
// WHY A STREAM
// A buffer input would broadcast one 8 KB spectrum to every output shard. A buffer is
// shared memory, so ADF must place all its consumers next to the memory of the producer --
// workable for the 8 shards of w1, but w3 needs 16, and with both layers placement fails.
// A stream multicast routes through the switch network instead and imposes no adjacency.
//
// WHY THE LOOP IS INSIDE OUT
// With the whole spectrum at hand the kernel would read X[c][k] freely:
//     Y[o][k] = sum_c X[c][k] * H[o][c][k]
// A stream can only be read once, in order, so the channel sum has to move outermost:
// each channel's spectrum arrives, is multiplied against that channel's slice of H for
// every output, and is discarded. What persists is OUT_CH*NFFT accumulators -- 2x64 for
// w3 -- rather than the whole IN_CH*NFFT spectrum: 1 KB of state instead of 8 KB.
//
// TWO PATHS, CHOSEN AT COMPILE TIME
// The accumulate path keeps OUT_CH*NFFT/8 accumulators live. That suits w3 (IN_CH=32,
// OUT_CH=2 per shard: 16 accumulators) but not w1 (IN_CH=2, OUT_CH=4: 32 accumulators,
// ~3 KB spilled to a 2 KB stack). w1's whole spectrum, however, is only 512 bytes -- so
// when IN_CH*NFFT is small the kernel buffers it on the stack and keeps the sum over
// channels innermost, with ONE accumulator live.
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
  // buffer the whole spectrum when it is at most 1 KB (w1: 2 x 64 cint16 = 512 B)
  static constexpr bool BUFFER_SPECTRUM = (IN_CH * NFFT <= 256);

private:
  // The buffered spectrum lives in the KERNEL OBJECT, not on the stack. As a local array
  // it cost 4,288 bytes of stack per core -- the compiler unrolls these short loops and
  // spills per-copy temporaries -- and because --aie.stacksize is global, that one kernel
  // forced a 6 KB stack onto every core in the design (~500 KB across the w1-only build).
  // As a member it is 512 bytes, on the eight w1 pointwise tiles only.
  alignas(32) cint16 xs_buf[BUFFER_SPECTRUM ? IN_CH * NFFT : 8];

public:
  static_assert(NFFT % V == 0, "NFFT must be a multiple of the cint16 vector width");

  void run(input_stream<cint16>* __restrict in_spectra,
           const cint16 (&H)[OUT_CH * IN_CH * NFFT],
           output_buffer<cint16>& __restrict out_spectra);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_pointwise_s::run); }
};