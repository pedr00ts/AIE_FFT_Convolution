// Re-emits a cint16 window as a stream, so the output of the forward FFT can be multicast
// to the pointwise shards. One firing per FFT block.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned N>
class spectrum_stream {
public:
  static_assert(N % 8 == 0, "N must be a multiple of the cint16 vector width");
  void run(input_buffer<cint16>& __restrict in, output_stream<cint16>* __restrict out);
  static void registerKernelClass() { REGISTER_FUNCTION(spectrum_stream::run); }
};