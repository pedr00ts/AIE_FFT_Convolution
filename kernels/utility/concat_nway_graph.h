#pragma once
#include <adf.h>
#include "concat_nway_template.h"
using namespace adf;

// SEG   = values taken from each input per firing  (OPS * CHUNK)
// NCHUNK = firings per inference
template<unsigned NWAY, unsigned SEG, unsigned NCHUNK>
class concat_nway_graph : public graph {
public:
  kernel kk;
  port<input>  in[NWAY];
  port<output> data_o;

  concat_nway_graph() {
    kk = kernel::create_object<concat_nway<NWAY, SEG>>();
    source(kk) = "concat_nway_template.cpp";
    runtime<ratio>(kk) = 0.2;
    repetition_count(kk) = NCHUNK;

    for (unsigned n = 0; n < NWAY; n++) {
      connect<>(in[n], kk.in[n]);
      dimensions(kk.in[n]) = { SEG };
    }
    connect<>(kk.out[0], data_o);
    dimensions(kk.out[0]) = { NWAY * SEG };
  }
};