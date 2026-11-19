// overlap_framer.cpp -- see overlap_framer.h.
#include <adf.h>
#include <aie_api/aie.hpp>
#include "overlap_framer.h"

// 128-bit (8 x int16) stream writes: the native AIE1 stream word size, aligned loads only
// (every offset below is a multiple of 8 int16).
template<unsigned NIN, unsigned NWIN>
void framer_w1<NIN, NWIN>::run(input_buffer<TT_DATA>& __restrict in,
                               output_stream<TT_DATA>* __restrict out)
{
  const TT_DATA* p = in.data();
  for (unsigned f = 0; f < NWIN; f++) {
    const TT_DATA* w = p + f * PAY;
    for (unsigned j = 0; j < PAY; j += 8)
      chess_prepare_for_pipelining
    {
      writeincr(out, aie::load_v<8>(w + j));
    }
    if (f + 1 < NWIN) {
      const TT_DATA* nx = p + (f + 1) * PAY;      // next window's first 16 IQ pairs
      for (unsigned j = 0; j < CTX; j += 8) writeincr(out, aie::load_v<8>(nx + j));
    } else {
      for (unsigned j = 0; j < CTX; j += 8) writeincr(out, aie::zeros<TT_DATA, 8>());
    }
  }
}

template<unsigned C, unsigned BL, unsigned NB, unsigned BPW>
void framer_blk<C, BL, NB, BPW>::run(input_stream<TT_DATA>* __restrict in,
                                     output_buffer<TT_DATA>& __restrict out)
{
  TT_DATA* p = out.data();
  const unsigned f = cnt;

  // payload block 0 of this firing: from the stream on the first firing, else the block
  // read ahead by the previous firing
  if (f == 0) {
    for (unsigned j = 0; j < BLK; j += 8)
      chess_prepare_for_pipelining
    {
      aie::store_v(p + j, readincr_v<8>(in));
    }
  } else {
    for (unsigned j = 0; j < BLK; j += 16)
      chess_prepare_for_pipelining
    {
      aie::store_v(p + j, aie::load_v<16>(held + j));
    }
  }
  // payload blocks 1 .. BPW-1: straight from the stream
  for (unsigned j = BLK; j < BPW * BLK; j += 8)
    chess_prepare_for_pipelining
  {
    aie::store_v(p + j, readincr_v<8>(in));
  }
  // right context: first 16 samples per channel of the next block (read ahead), or zeros
  TT_DATA* ctx = p + BPW * BLK;
  if (f + 1 < NWIN) {
    for (unsigned j = 0; j < BLK; j += 8)
      chess_prepare_for_pipelining
    {
      aie::store_v(held + j, readincr_v<8>(in));
    }
    for (unsigned c = 0; c < C; c++)
      aie::store_v(ctx + c * CTX, aie::load_v<16>(held + c * BL));
  } else {
    for (unsigned j = 0; j < C * CTX; j += 16)
      aie::store_v(ctx + j, aie::zeros<TT_DATA, 16>());
  }
  cnt = (f + 1 == NWIN) ? 0 : f + 1;
}
