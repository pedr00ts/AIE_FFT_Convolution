// overlap_framer.h -- give each firing of a direct convolution its right-hand neighbours.
//
// The direct conv kernels split a layer's sequence into firings. A firing's input buffer
// holds only its own samples, so conv1d_w1 / conv1d_template zero-pad the right edge of every
// firing, which differs from the trained network's continuous 'same' convolution at each
// internal boundary ((K-1)/2 wrong outputs per boundary). These framers sit in front of the
// _xe conv kernels and append, after each firing's payload, the first 16 samples of the NEXT
// firing (zeros after the last firing of an inference). The conv kernels' left context is
// already exact (left_ctx), so with this the whole layer is exact.
//
// Both framers have a buffer input and a STREAM output: a stream kernel may write a different
// amount in different firings, which is what lets framer_blk emit a firing's context as soon
// as the next block arrives, without holding any data back.
//
//   framer_w1<NIN, NWIN>   in front of conv1d_w1_xe. Input: one whole frame of NIN int16
//                          (interleaved I/Q), once per inference. Output: NWIN windows of
//                          NIN/NWIN payload + 32 context int16 (16 IQ pairs), back to back.
//
//   framer_blk<C, BL, NB, BPW>  in front of conv1d_template_xe. STREAM input: the producer's
//                          (a pool's) blocks of C channels x BL samples, channel-major, NB per
//                          inference, arriving in order. BUFFER output, one per conv firing
//                          (repetition NB/BPW): blocks f*BPW .. f*BPW+BPW-1 unchanged, then
//                          C x 16 context values (channel-major) = the first 16 samples of block
//                          (f+1)*BPW of every channel, zeros for the last firing. That is exactly
//                          conv1d_template_xe's input layout. The look-ahead block is read into
//                          `held` and becomes the next firing's first payload block, so firing f
//                          reads 3 blocks (f = 0), 2, ..., or 1 (last) from the stream: a stream
//                          input may take a different amount per firing.
//                          Why a buffer output: the design multicasts a BUFFER output (the
//                          pool's) to the 24 conv instances through the stream switch; a
//                          kernel STREAM output feeding 24 buffer inputs exceeded the framer's
//                          128 KB memory limit at compile time (aiecompiler 77-21910).
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
using namespace adf;

template<unsigned NIN, unsigned NWIN>
class framer_w1 {
public:
  typedef int16 TT_DATA;
  static constexpr unsigned PAY = NIN / NWIN;      // payload int16 per window (interleaved)
  static constexpr unsigned CTX = 32;              // 16 IQ pairs
  static_assert(NIN % NWIN == 0 && PAY % 32 == 0, "window payload must be whole 16-pair vectors");
  void run(input_buffer<TT_DATA>& __restrict in, output_stream<TT_DATA>* __restrict out);
  static void registerKernelClass() { REGISTER_FUNCTION(framer_w1::run); }
};

template<unsigned C, unsigned BL, unsigned NB, unsigned BPW>
class framer_blk {
public:
  typedef int16 TT_DATA;
  static constexpr unsigned CTX  = 16;             // context samples per channel
  static constexpr unsigned NWIN = NB / BPW;       // conv firings per inference
  static constexpr unsigned BLK  = C * BL;         // values per block
  static constexpr unsigned WIN  = BPW * BLK + C * CTX;
  static_assert(BL % 16 == 0 && BL >= CTX, "block length: multiple of 16, at least 16");
  static_assert(NB % BPW == 0, "a conv firing must cover whole blocks");
  framer_blk() : cnt(0) {}
  void run(input_stream<TT_DATA>* __restrict in, output_buffer<TT_DATA>& __restrict out);
  static void registerKernelClass() { REGISTER_FUNCTION(framer_blk::run); }
private:
  alignas(32) TT_DATA held[BLK];                   // look-ahead block = next firing's first block
  unsigned cnt;                                    // conv firing index within the inference
};
