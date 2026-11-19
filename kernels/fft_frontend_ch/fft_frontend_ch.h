// fft_frontend_ch.h -- STREAM-fed overlap-save framing for a deep layer, NO staging buffer.
//
// WHY A STREAM
// An ADF window is delivered whole to every consumer, so a layer input cannot be sharded
// by channel with window connections -- each shard would get all IN_CH channels, and a
// full w3 input is [24][512] = 24 KB, most of a tile. A stream is pulled value by value,
// so this kernel reads everything w2 produces and keeps only its own CH channels.
//
// WHY NO STAGING BUFFER
// Samples go STRAIGHT into the output buffer as they arrive, rather than being gathered into
// a [CH][NSAMP] member array first: such an array is 8 KB of kernel object, and in this
// design it faulted on its first vector load. Each sample lands in one or two blocks -- at
// most two, since NFFT < 2L -- so the scatter is bounded. The kernel object is empty, and
// the tile holds only the 18 KB output.
//
//   in  : stream of IN_NCHUNK*IN_CH*IN_CHUNK int16, chunked as the PRODUCER emits it
//   out : NBLOCKS * CH * NFFT cint16
//
// IN_NCHUNK is the producer's chunking and is NOT this layer's output chunking: w2 emits
// 8 firings of [24][64] while w3 emits 4 of [24][128].
//
// PREPEND = (K-1)/2 zeros before sample 0 (the convolution is CENTRED).
// DISCARD = K-1 leading samples, dropped downstream by fft_save_regroup.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
class fft_frontend_ch {
public:
  static constexpr unsigned L        = NFFT - (K - 1);
  static constexpr unsigned SKEW     = (K - 1) / 2;
  static constexpr unsigned IN_CHUNK = NSAMP / IN_NCHUNK;
  static_assert(NFFT < 2 * L, "a sample must fall in at most two blocks");

  void run(input_stream<int16>* __restrict data_i,
           output_buffer<cint16>& __restrict out_blocks);

  static void registerKernelClass() { REGISTER_FUNCTION(fft_frontend_ch::run); }
};