#pragma once
#include <adf.h>
#include "concat_spectrum.h"
using namespace adf;

// SEG    = cint16 taken from each shard per firing = CH_PER_SHARD * NFFT
// NBLOCKS = firings per inference
template<unsigned NWAY, unsigned SEG, unsigned NBLOCKS>
class concat_spectrum_graph : public graph {
public:
  kernel kk;
  port<input>  in[NWAY];
  port<output> out_spectra;

  concat_spectrum_graph() {
    kk = kernel::create_object<concat_spectrum<NWAY, SEG>>();
    source(kk) = "concat_spectrum.cpp";
    runtime<ratio>(kk) = 0.3;
    repetition_count(kk) = NBLOCKS;

    for (unsigned n = 0; n < NWAY; n++) {
      connect<>(in[n], kk.in[n]);
      dimensions(kk.in[n]) = { SEG };
    }
    connect<stream>(kk.out[0], out_spectra);   // stream: no dimensions(), no adjacency
  }
};