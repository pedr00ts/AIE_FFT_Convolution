// Pointwise products of a full-length FFT layer, one input channel per kernel, with the sum
// over input channels carried along a cascade chain.
// Each kernel holds the spectra of one input channel for OG output channels (at most 16 KB)
// and adds its products to the partial sums from the cascade. The last kernel shifts by
// SHIFT_MUL and writes the OG output spectra. Partial sums travel as cacc48, so the sum is
// exact.
// CL: lanes per cascade transfer (8, or 4 for one 384-bit AIE1 cascade word).
// SAT (last kernel): 1 saturates before the final shift, as the model does.
// Ports:
//   first: in[0] X (NFFT cint16), in[1] H (OG * NFFT, async RTP), out[0] cascade
//   mid  : in[0] X, in[1] H, in[2] cascade, out[0] cascade
//   last : in[0] X, in[1] H, in[2] cascade, out[0] Y (OG * NFFT cint16, [o][bin])
//   last2: as last, with the outputs in two halves for two inverse transforms (the DSP
//          Library computes 4 blocks of 1,024 per firing wrongly: designs/test/fft_windows)
//   last4: as last, with the outputs in four quarters
// H is [o][bin] for this kernel's input channel: data/<layer>_hcas_<c>_<g>-rtp.txt.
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
