#!/usr/bin/env python3
"""
Add an x86sim output after every FFT convolution layer of a copy of a design.

    cp -r designs/C3-24-K15/fft-sync /tmp/x86chk && cd /tmp/x86chk && python3 <repo>/analysis/add_taps.py

Run it in a copy, never in the design itself. It adds a graph output tap_wN to
radioml_top_graph.h for every convolution layer wN, on the buffer that feeds the next pool,
and an output_plio writing data/tap_wN.txt to radioml_top_app.cpp. Running it twice changes
nothing.
"""
import re, sys

g = open("radioml_top_graph.h").read()
app = open("radioml_top_app.cpp").read()
if "tap_w" in g:
    sys.exit("already tapped")

taps = []
for m in re.finditer(r"connect<>\s+net_w(\d+)_in\s*\(\s*([\w\.\[\]]+)\s*,\s*layer_w\1_0\.data_i\s*\)\s*;", g):
    pool, src = int(m.group(1)), m.group(2)
    if pool % 2 == 0 and not src.startswith("layer_w"):      # a conv layer's output, not a pool's
        taps.append((pool - 1, src))
if not taps:
    sys.exit("no conv-layer outputs found (expected 'connect<> net_w2_in (cat_w1.data_o, layer_w2_0.data_i);')")

ports = "  port<output> " + ", ".join(f"tap_w{n}" for n, _ in taps) + ";   // x86 debug taps\n"
g = re.sub(r"(  port<output>\s+data_o;\n)", r"\1" + ports, g, count=1)
conn = "".join(f"    connect<>({src}, tap_w{n});   // x86 debug tap\n" for n, src in taps)
i = g.rstrip().rfind("}")                       # end of the class
j = g.rfind("}", 0, i)                          # end of the constructor
g = g[:j] + conn + "  " + g[j:]
if ports not in g:
    sys.exit("could not place the port declaration; edit radioml_top_graph.h by hand")

decl = "".join(f"  output_plio plio_tap_w{n};\n" for n, _ in taps)
app, k = re.subn(r"(  output_plio\s+plio_out_data_o;\n)", r"\1" + decl, app, count=1)
mk = "".join(f'    plio_tap_w{n} = output_plio::create("plio_tap_w{n}", plio_64_bits, "data/tap_w{n}.txt");\n'
             f"    connect<>(dut.tap_w{n}, plio_tap_w{n}.in[0]);\n" for n, _ in taps)
app, k2 = re.subn(r"(    connect<>\(dut\.data_o,\s*plio_out_data_o\.in\[0\]\);\n)", r"\1" + mk, app, count=1)
if not (k and k2):
    sys.exit("radioml_top_app.cpp: did not find 'output_plio plio_out_data_o;' and its connect; edit by hand")
open("radioml_top_graph.h", "w").write(g)
open("radioml_top_app.cpp", "w").write(app)
print("tapped:", ", ".join(f"w{n} <- {src}" for n, src in taps))
print("x86sim will write x86simulator_output/data/" + ", ".join(f"tap_w{n}.txt" for n, _ in taps))