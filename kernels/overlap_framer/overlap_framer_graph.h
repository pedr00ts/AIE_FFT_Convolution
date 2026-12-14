// Graphs of framer_w1 and framer_blk (see overlap_framer.h).
#pragma once
#include <adf.h>
#include "overlap_framer.h"
using namespace adf;

// One frame in; stream out: NWIN windows of NIN/NWIN + 32 int16.
template<unsigned NIN, unsigned NWIN>
class framer_w1_graph : public graph {
public:
  kernel kk;
  port<input>  data_i;
  port<output> data_o;
  framer_w1_graph() {
    kk = kernel::create_object<framer_w1<NIN, NWIN>>();
    source(kk) = "overlap_framer.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = 1;          // one whole frame per inference
    connect<>(data_i, kk.in[0]);   dimensions(kk.in[0]) = { NIN };
    connect<>(kk.out[0], data_o);
  }
};

// Stream in (NB blocks of C x BL per inference); one buffer out per conv firing, in
// conv1d_template_xe's layout.
template<unsigned C, unsigned BL, unsigned NB, unsigned BPW>
class framer_blk_graph : public graph {
public:
  kernel kk;
  port<input>  data_i;
  port<output> data_o;
  framer_blk_graph() {
    kk = kernel::create_object<framer_blk<C, BL, NB, BPW>>();
    source(kk) = "overlap_framer.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = NB / BPW;
    connect<>(data_i, kk.in[0]);
    connect<>(kk.out[0], data_o);   dimensions(kk.out[0]) = { framer_blk<C, BL, NB, BPW>::WIN };
  }
};
