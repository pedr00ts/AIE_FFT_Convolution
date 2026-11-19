// spectrum_stream.h -- re-emit a window of cint16 as a stream.
//
// The DSPLib forward FFT can only produce a window. Broadcasting that window to every
// output shard forces ADF to place all consumers adjacent to its memory group -- the
// constraint the stream multicast exists to remove. This kernel sits between the two:
// one window in, one stream out, and the stream then multicasts to every shard through
// the switch network with no adjacency requirement.
//
// One firing per FFT block (repetition_count = NBLOCKS), N cint16 each.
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