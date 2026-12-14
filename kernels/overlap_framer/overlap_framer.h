// Framers that give each firing of a direct convolution the samples after it.
// Without them the right edge of every firing is zero-padded, which differs from the
// network's 'same' convolution at each boundary between firings. The framers append the
// first 16 samples of the next firing (zeros after the last) to each firing's payload.
//   framer_w1<NIN, NWIN>        before conv1d_w1_xe. Buffer in: one frame of NIN int16, I/Q
//                               interleaved. Stream out: NWIN windows of NIN/NWIN + 32 int16.
//   framer_blk<C, BL, NB, BPW>  before conv1d_template_xe. Stream in: NB blocks of C x BL per
//                               inference. Buffer out, once per conv firing: BPW blocks, then
//                               C x 16 context values. The look-ahead block is kept for the
//                               next firing.
// framer_blk's output is a buffer: a stream output feeding 24 buffer inputs exceeded the
// framer's memory limit at compile time.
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
