// test_graph.h -- DSP Library FFTs at the point sizes and blocks per firing of the full designs,
// each on its own PLIO ports, to compare the x86 and AI Engine simulations (compare.py).
// GENERATED from configs.py by gen_graph.py (make test) -- edit configs.py
#pragma once
#include <adf.h>
#include "fft_ifft_dit_1ch_graph.hpp"
using namespace adf;
namespace dsplib = xf::dsp::aie::fft::dit_1ch;

class test_graph : public graph {
public:
  input_plio pi_i1024x4; output_plio po_i1024x4;
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 1024, 0, 8, 1, 0, 4096> f_i1024x4;
  input_plio pi_i256x8; output_plio po_i256x8;
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 256, 0, 6, 1, 0, 2048> f_i256x8;
  input_plio pi_i256x16; output_plio po_i256x16;
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 256, 0, 6, 1, 0, 4096> f_i256x16;
  input_plio pi_i1024x4b; output_plio po_i1024x4b;
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 1024, 0, 8, 1, 0, 4096> f_i1024x4b;
  input_plio pi_i1024x4s10; output_plio po_i1024x4s10;
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 1024, 0, 10, 1, 0, 4096> f_i1024x4s10;
  test_graph() {
    pi_i1024x4 = input_plio::create("i_i1024x4", plio_64_bits, "data/in_i1024x4.txt");
    po_i1024x4 = output_plio::create("o_i1024x4", plio_64_bits, "data/out_i1024x4.txt");
    connect<>(pi_i1024x4.out[0], f_i1024x4.in[0]); connect<>(f_i1024x4.out[0], po_i1024x4.in[0]);
    pi_i256x8 = input_plio::create("i_i256x8", plio_64_bits, "data/in_i256x8.txt");
    po_i256x8 = output_plio::create("o_i256x8", plio_64_bits, "data/out_i256x8.txt");
    connect<>(pi_i256x8.out[0], f_i256x8.in[0]); connect<>(f_i256x8.out[0], po_i256x8.in[0]);
    pi_i256x16 = input_plio::create("i_i256x16", plio_64_bits, "data/in_i256x16.txt");
    po_i256x16 = output_plio::create("o_i256x16", plio_64_bits, "data/out_i256x16.txt");
    connect<>(pi_i256x16.out[0], f_i256x16.in[0]); connect<>(f_i256x16.out[0], po_i256x16.in[0]);
    pi_i1024x4b = input_plio::create("i_i1024x4b", plio_64_bits, "data/in_i1024x4b.txt");
    po_i1024x4b = output_plio::create("o_i1024x4b", plio_64_bits, "data/out_i1024x4b.txt");
    connect<>(pi_i1024x4b.out[0], f_i1024x4b.in[0]); connect<>(f_i1024x4b.out[0], po_i1024x4b.in[0]);
    pi_i1024x4s10 = input_plio::create("i_i1024x4s10", plio_64_bits, "data/in_i1024x4s10.txt");
    po_i1024x4s10 = output_plio::create("o_i1024x4s10", plio_64_bits, "data/out_i1024x4s10.txt");
    connect<>(pi_i1024x4s10.out[0], f_i1024x4s10.in[0]); connect<>(f_i1024x4s10.out[0], po_i1024x4s10.in[0]);
  }
};
