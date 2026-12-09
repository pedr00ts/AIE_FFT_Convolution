// fft_pw_cascade.h -- pointwise products of a full-length FFT layer, one input channel per
// kernel, the sum over input channels carried along an AIE cascade chain.
//
// WHY THIS SPLIT
// With one block per channel (full convolution, NFFT >= T + K - 1), the spectra of one output
// channel over all input channels no longer fit a kernel: w3 of an 8-filter network needs
// 1,024 bins x 8 channels x 4 B = 32 KB, against the 16 KB a shard of fft_pointwise_s holds.
// Here each kernel holds the spectra of ONE input channel for a group of OG output channels,
// NFFT x OG x 4 B <= 16 KB, and receives only that channel's spectrum, straight from its own
// forward transform. The kernels of a chain, one per input channel, add their products to the
// partial sums arriving on the cascade input and pass them on; the last kernel of the chain
// rounds once by SHIFT_MUL, as fft_pointwise_s does after its sum over channels, and writes
// the OG output spectra for one inverse transform.
//
// WHAT IT REMOVES
// No merge kernel and no spectrum broadcast stream: a forward spectrum goes to the chains that
// need it (one to four) as a double-buffered buffer, so a kernel never reads while it computes.
//
// Partial sums travel as cacc48 (48-bit real and imaginary parts), so the chain sum is exact,
// and the arithmetic equals fft_pointwise_s summing the same channels in one kernel.
//
// CL: lanes per cascade transfer. 8 writes the 8-lane accumulator in one call (the first
// version); 4 writes it as two 4-lane halves, one native 384-bit AIE1 cascade word each.
// SAT (last kernel only): 1 sets saturating conversion explicitly before the final shift, as
// the model saturates; 0 leaves the core's mode as it is, as fft_pointwise_s does, and the
// default mode wraps on overflow in both simulators (designs/test/fft_full_parts). The
// generator uses SAT = 1.
//
// Ports (in the order of run's arguments):
//   first : in[0] X (NFFT cint16)  in[1] H (OG*NFFT, async RTP)  out[0] cascade
//   mid   : in[0] X  in[1] H  in[2] cascade                      out[0] cascade
//   last  : in[0] X  in[1] H  in[2] cascade                      out[0] Y (OG*NFFT cint16, [o][bin])
//   last2 : as last, but out[0] holds outputs 0..OG/2-1 and out[1] outputs OG/2..OG-1, so each
//           inverse transform takes OG/2 blocks (the DSP Library gets 4 blocks of 1,024 per
//           firing wrong on the AI Engine, 2 right: designs/test/fft_windows)
//   last4 : four outputs of OG/4 channels each, out[q] = outputs q*OG/4..(q+1)*OG/4-1, so the
//           layer's inverse transforms and save kernels each handle a quarter of the chain's
//           channels and run side by side (gen_fft_graph.py --save-max-samples)
// H is [o][bin] for this kernel's input channel: data/<layer>_hcas_<c>_<g>-rtp.txt.
// Every kernel walks bins in vectors of 8 and, per vector, the OG outputs: the cascade carries
// the partial sums in that order.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
using namespace adf;

template<unsigned NFFT, unsigned OG, unsigned CL = 8>
class fft_pw_cascade_first {
public:
  static_assert(NFFT % 8 == 0, "NFFT must be a multiple of the cint16 vector width");
  void run(input_buffer<cint16>& __restrict x, const cint16 (&H)[OG * NFFT],
           output_cascade<cacc48>* __restrict cout);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_pw_cascade_first::run); }
};

template<unsigned NFFT, unsigned OG, unsigned CL = 8>
class fft_pw_cascade_mid {
public:
  static_assert(NFFT % 8 == 0, "NFFT must be a multiple of the cint16 vector width");
  void run(input_buffer<cint16>& __restrict x, const cint16 (&H)[OG * NFFT],
           input_cascade<cacc48>* __restrict cin, output_cascade<cacc48>* __restrict cout);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_pw_cascade_mid::run); }
};

template<unsigned NFFT, unsigned OG, unsigned SHIFT_MUL, unsigned CL = 8, unsigned SAT = 0>
class fft_pw_cascade_last {
public:
  static_assert(NFFT % 8 == 0, "NFFT must be a multiple of the cint16 vector width");
  void run(input_buffer<cint16>& __restrict x, const cint16 (&H)[OG * NFFT],
           input_cascade<cacc48>* __restrict cin, output_buffer<cint16>& __restrict y);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_pw_cascade_last::run); }
};

template<unsigned NFFT, unsigned OG, unsigned SHIFT_MUL, unsigned CL = 8, unsigned SAT = 0>
class fft_pw_cascade_last2 {
public:
  static_assert(NFFT % 8 == 0, "NFFT must be a multiple of the cint16 vector width");
  static_assert(OG % 2 == 0, "the outputs are split in two halves");
  void run(input_buffer<cint16>& __restrict x, const cint16 (&H)[OG * NFFT],
           input_cascade<cacc48>* __restrict cin,
           output_buffer<cint16>& __restrict y0, output_buffer<cint16>& __restrict y1);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_pw_cascade_last2::run); }
};

template<unsigned NFFT, unsigned OG, unsigned SHIFT_MUL, unsigned CL = 8, unsigned SAT = 0>
class fft_pw_cascade_last4 {
public:
  static_assert(NFFT % 8 == 0, "NFFT must be a multiple of the cint16 vector width");
  static_assert(OG % 4 == 0, "the outputs are split in four quarters");
  void run(input_buffer<cint16>& __restrict x, const cint16 (&H)[OG * NFFT],
           input_cascade<cacc48>* __restrict cin,
           output_buffer<cint16>& __restrict y0, output_buffer<cint16>& __restrict y1,
           output_buffer<cint16>& __restrict y2, output_buffer<cint16>& __restrict y3);
  static void registerKernelClass() { REGISTER_FUNCTION(fft_pw_cascade_last4::run); }
};
