// Joins the spectra of one block from the frontend shards into one stream.
// The pointwise stage needs every input channel at every bin, so the shards are joined block
// by block. The output is a stream: a buffer read by every pointwise shard would force them
// all next to this kernel and fail placement.
//   in : NWAY x (CH * NFFT) cint16, one block from each shard
//   out: stream of NWAY * CH * NFFT cint16, channels in ascending order
// NWAY = 2, 3 or 4, one specialisation each, as ADF needs a fixed run() parameter list.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned NWAY, unsigned SEG> class concat_spectrum;   // only 2, 3, 4 exist

template<unsigned SEG>
class concat_spectrum<2, SEG> {
public:
  void run(input_buffer<cint16>& __restrict i0, input_buffer<cint16>& __restrict i1,
           output_stream<cint16>* __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_spectrum::run); }
};

template<unsigned SEG>
class concat_spectrum<3, SEG> {
public:
  void run(input_buffer<cint16>& __restrict i0, input_buffer<cint16>& __restrict i1,
           input_buffer<cint16>& __restrict i2,
           output_stream<cint16>* __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_spectrum::run); }
};

template<unsigned SEG>
class concat_spectrum<4, SEG> {
public:
  void run(input_buffer<cint16>& __restrict i0, input_buffer<cint16>& __restrict i1,
           input_buffer<cint16>& __restrict i2, input_buffer<cint16>& __restrict i3,
           output_stream<cint16>* __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_spectrum::run); }
};