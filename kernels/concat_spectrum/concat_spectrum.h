// concat_spectrum.h -- re-assemble one block's full spectrum from the frontend shards.
//
// The frontend is split over INPUT channels because a whole layer input does not fit a
// tile. But the pointwise stage needs every input channel's spectrum at every bin:
//
//     Y[o][k] = sum_c X[c][k] * H[o][c][k]
//
// That channel sum is convolution itself, not an artifact of the transform -- the direct
// kernel reads all input channels too. So the shards have to be re-joined, and this kernel
// does it one BLOCK at a time rather than one inference at a time, which keeps the
// buffers small:
//
//     repetition_count = NBLOCKS
//     in  : NWAY x (CH * NFFT)  cint16   (one block, from each frontend shard)
//     out : STREAM of (NWAY*CH) * NFFT cint16 (one block, all input channels)
//
// THE OUTPUT IS A STREAM, NOT A WINDOW. Every output shard needs this same spectrum, and
// a window broadcast makes ADF place all 16 consumers adjacent to this kernel's memory
// group -- which is what defeated global placement once both FFT layers were present. A
// stream multicast routes through the switch network and imposes no adjacency; the direct
// network already fans out 16 ways that way. The consumer is fft_pointwise_s, which
// accumulates channel by channel as the spectrum arrives rather than indexing into it.
//
// NWAY = 2, 3 OR 4 (specialised below). ADF needs a fixed run() parameter list, so each
// shard count has its own specialisation; all share one copy routine. With 24 filters, w3
// takes 3 frontends and w5 takes 2.
//
// For w3 with 3 shards of 8 channels: 3 x 2 KB in, 6 KB out, one firing per block.
// Shard s holds channels s*CH..s*CH+CH-1 and they are concatenated in order, so the
// result is in ascending channel order and H needs no permutation.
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