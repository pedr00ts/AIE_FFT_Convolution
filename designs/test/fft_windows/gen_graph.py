#!/usr/bin/env python3
"""Writes test_graph.h from configs.py."""
from configs import CONFIGS, unpack
lines = ["// test_graph.h -- DSP Library FFTs at the point sizes and blocks per firing of the full designs,",
         "// each on its own PLIO ports, to compare the x86 and AI Engine simulations (compare.py).",
         "// GENERATED from configs.py by gen_graph.py (make test) -- edit configs.py",
         "#pragma once", "#include <adf.h>", '#include "fft_ifft_dit_1ch_graph.hpp"', "using namespace adf;",
         "namespace dsplib = xf::dsp::aie::fft::dit_1ch;", "", "class test_graph : public graph {", "public:"]
for name, n, fr, inv, sh, casc in map(unpack, CONFIGS):
    lines.append(f"  input_plio pi_{name}; output_plio po_{name};")
    lines.append(f"  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, {n}, {0 if inv else 1}, {sh}, {casc}, 0, {n * fr}> f_{name};")
lines.append("  test_graph() {")
for name, n, fr, inv, sh, casc in map(unpack, CONFIGS):
    lines.append(f'    pi_{name} = input_plio::create("i_{name}", plio_64_bits, "data/in_{name}.txt");')
    lines.append(f'    po_{name} = output_plio::create("o_{name}", plio_64_bits, "data/out_{name}.txt");')
    lines.append(f"    connect<>(pi_{name}.out[0], f_{name}.in[0]); connect<>(f_{name}.out[0], po_{name}.in[0]);")
lines += ["  }", "};"]
open("test_graph.h", "w").write("\n".join(lines) + "\n")
print("wrote test_graph.h")
