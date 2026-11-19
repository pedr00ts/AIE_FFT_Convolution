// fft_frontend_ch_async.h -- fft_frontend_ch with a PER-BLOCK asynchronous output.
//
// fft_frontend_ch writes every block of the inference into one output window
// (NBLOCKS*CH*NFFT cint16, 18 KB for w3), so the forward FFT cannot start on block 0
// until the last input chunk has arrived and been framed. That window is a
// whole-inference barrier. Here the output is an output_async_buffer of ONE block
// (CH*NFFT cint16): the kernel still fires once per inference and drains the stream in
// the same order, but releases each block as soon as all its samples have arrived, so
// the forward FFT works on block b while later chunks are still coming in.
//
// Samples are kept in a per-channel ring on the stack (no member array: see the note in
// fft_frontend_ch.h about the 8 KB member array that faulted). Block b needs input
// samples [b*L - SKEW, b*L - SKEW + NFFT); it is emitted after the first chunk that
// completes that range, at which point every sample it needs lies within the last
// NFFT + IN_CHUNK - 1 samples received, so a ring of that length (rounded up to a power
// of two, for a mask instead of a modulo) always holds it.
//
// Output values are IDENTICAL to fft_frontend_ch (same blocks, same zero padding, same
// zero imaginary parts); only the buffer handling differs.
//
//   in  : stream of IN_NCHUNK*IN_CH*IN_CHUNK int16, chunk-major as the producer emits it
//   out : NBLOCKS acquires per firing of CH*NFFT cint16 each (ping-pong by default)
//   stack: CH*RING*2 bytes for the ring; the graph sets stack_size accordingly
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

// smallest power of two >= v (at least 16). At namespace scope: inside the class it could
// not be used for the static constants below (clang: class not yet complete).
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