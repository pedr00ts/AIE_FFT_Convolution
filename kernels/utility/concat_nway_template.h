// concat_nway_template.h -- N-way sequential concatenation, one chunk per firing.
//
// Reassembles the FFT layer's per-shard outputs into the [channels][chunk] blocks the
// rest of the network moves. With repetition_count = NCHUNK, each firing reads SEG int16
// from every input and writes them end to end:
//
//     out[firing] = [ in0 SEG | in1 SEG | ... | in(N-1) SEG ]
//
// Because shard s holds channels s*SEG/CHUNK .. and the shards are concatenated in order,
// the result is in ascending channel order with no permutation needed. That only works
// because fft_save_regroup emits chunk-major -- see the note in its header.
//
// NWAY = 2..8, one specialisation each: ADF needs a fixed run() parameter list, and a
// tile takes at most 8 incoming DMA channels, so 8 is also the hardware ceiling. The
// 24-filter designs use the 6-way merge.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned NWAY, unsigned SEG> class concat_nway;   // only 2..8 exist

template<unsigned SEG>
class concat_nway<2, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};

template<unsigned SEG>
class concat_nway<3, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};

template<unsigned SEG>
class concat_nway<4, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};

template<unsigned SEG>
class concat_nway<5, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};

template<unsigned SEG>
class concat_nway<6, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4, input_buffer<TT>& __restrict i5,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};

template<unsigned SEG>
class concat_nway<7, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4, input_buffer<TT>& __restrict i5, input_buffer<TT>& __restrict i6,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};

template<unsigned SEG>
class concat_nway<8, SEG> {
public:
  typedef int16 TT;
  void run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4, input_buffer<TT>& __restrict i5, input_buffer<TT>& __restrict i6, input_buffer<TT>& __restrict i7,
           output_buffer<TT>& __restrict o);
  static void registerKernelClass() { REGISTER_FUNCTION(concat_nway::run); }
};