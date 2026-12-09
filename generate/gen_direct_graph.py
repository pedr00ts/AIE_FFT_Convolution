#!/usr/bin/env python3
"""
gen_direct_graph.py -- the direct-convolution design of a trained network (networks/<name>/arch.json):
radioml_top_graph.h and radioml_top_app.cpp.

Run it in the design directory after gen_vectors.py, which writes the per-instance weights:

    GV_SUBSET=$RADIOML_DATA/calib.hdf5 python3 generate/gen_vectors.py --run networks/C4-24 \
        --instances '{"w1":2,"w3":24,"w5":12,"w7":6}'
    python3 generate/gen_direct_graph.py --run networks/C4-24 \
        --instances '{"w1":2,"w3":24,"w5":12,"w7":6}' --concat nway --max-fanin 6 \
        --double-buffer --exact-edges --out .

Wiring:
  * a layer divided into n instances receives its input by stream multicast (FIFO depth 512),
    and its output is joined by concatenation kernels; a single instance is fed a buffer with
    no FIFO
  * instances divide the output channels contiguously, as gen_vectors.py cuts the weights
  * every pool is max_pool1d_graph_template<N, channels[, firings]>; a stage whose kernel size is 0 in
    arch.json keeps only its pool
  * convolution layers split the signal so that each firing holds 128 samples
Instance counts may be any divisor of the channel count. The outputs are joined by:
  * a power of two  -> a binary tree of 2-way concat_template kernels (--concat nway overrides)
  * any other count -> concat_nway kernels of at most --max-fanin inputs, in as many levels as
                       needed, since a tile accepts at most 8 incoming DMA channels
--exact-edges replaces the kernels of every layer fired more than once per inference by their
exact-edge versions, fed by a framer that gives each firing the samples on either side of it,
so that the firings together compute the convolution of the whole frame.
"""
import argparse, json, math, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--instances", default="{}")
ap.add_argument("--out", default=".")
ap.add_argument("--iterations", type=int, default=16)
ap.add_argument("--max-fanin", type=int, default=8,
                help="most inputs any n-way merge takes (2..8); lower values ease placement")
ap.add_argument("--double-buffer", action="store_true",
                help="double-buffer the conv layers' data windows (needs the updated conv1d_graph_template.h)")
ap.add_argument("--concat", choices=("auto", "nway"), default="auto",
                help="auto: binary trees for power-of-two counts, n-way otherwise; nway: n-way everywhere")
ap.add_argument("--exact-edges", action="store_true",
                help="exact-edge kernels and framers for every layer fired more than once per inference")
ap.add_argument("--io", choices=("plio", "gmio"), default="plio",
                help="plio: file-fed ports for x86sim and aiesim; gmio: host-driven ports for the board")
a = ap.parse_args()
# The dense layers take SELU and softmax from lookup tables, written by gen_vectors.py.
for _t in ("w16_selu", "w17_selu", "w18_softmax"):
    if not os.path.exists(os.path.join(a.out, "data", f"{_t}_lut-rtp.txt")):
        sys.exit(f"data/{_t}_lut-rtp.txt missing: run gen_vectors.py first")
arch = json.load(open(os.path.join(a.run, "arch.json")))
F, KS = arch["filters"], arch["kernels"]
INST = json.loads(a.instances)
convs = [(s, f"w{2*s+1}") for s, k in enumerate(KS) if k]
# The weight shards in data/ must have been cut for this division (gen_vectors.py writes
# data/instances.json); otherwise the app would load files of the wrong length.
_ij = os.path.join(a.out, "data", "instances.json")
if os.path.exists(_ij):
    _have = json.load(open(_ij)); _want = {nm: INST.get(nm, 1) for _, nm in convs}
    if _have != _want:
        sys.exit(f"data/ holds shards for {_have}, but this graph is for {_want}.\n"
                 f"Rerun gen_vectors.py --instances '{json.dumps(_want)}' first.")
for s, nm in convs:
    n = INST.get(nm, 1)
    if F % n:
        sys.exit(f"{nm}: {n} instances -- must divide {F}")
    if n > 8 and not any(n % g == 0 and n // g <= 8 and g <= 8 for g in range(2, 9)):
        sys.exit(f"{nm}: {n} instances cannot be grouped into <= 8-input concats")
    if KS[s] % 2 == 0 or KS[s] > 31:
        sys.exit(f"{nm}: K={KS[s]}; the direct kernels support odd K up to 31 "
                 "(one sliding multiply-accumulate per 8 taps)")
if not KS[0]:
    sys.exit("stage 0 must have a convolution (w1)")

L = lambda s: 1024 >> s                      # signal length entering stage s
NSPLIT = lambda s: max(1, L(s) // 128)       # conv firings per inference: 128 samples each

def pool_nsplit(N, C):
    """Firings per inference of the pool taking N samples of C channels: what the memory
    budget of max_pool1d_graph_template asks for, raised to the layout contract's N / 128
    (one firing per 128-sample chunk) when that is more, as it is below 24 channels."""
    c = max(1, math.ceil(N * C * 8 / 32768)); p = 1
    while p < c: p <<= 1
    return max(p, N // 128)

def pool_decl(N, C, name):
    """the pool's declaration; the requested split is written only where it differs from the
    memory budget's, so the 24-channel designs keep their exact graphs"""
    c = max(1, math.ceil(N * C * 8 / 32768)); mem = 1
    while mem < c: mem <<= 1
    ns = pool_nsplit(N, C)
    return f"max_pool1d_graph_template<{N}, {C}" + (f", {ns}" if ns != mem else "") + f"> {name};"

# LAYOUT CONTRACT between a pool and the conv after it. conv1d_template, for layers of 128+
# samples, reads each firing's input as TWO consecutive pool outputs of NSAMP_S/2 = 64
# samples per channel ([C][64] then [C][64] -- its s0/s1 sources). So the pool feeding such a
# layer must fire exactly NSAMP/128 times per inference. The pool picks its split from its
# memory budget; at 32 and 24 channels that agrees with this contract, below 24 it gives fewer
# firings (w2 would emit [C][128] per firing and w3 would silently read scrambled channels), so
# pool_nsplit() raises the split to the contract's and the pool takes it as a template argument.
for s in range(1, 7):
    if KS[s] and L(s) >= 128:
        ps = pool_nsplit(L(s - 1), F)                 # pool at the end of stage s-1
        need = L(s - 1) // 128
        if ps != need:
            sys.exit(f"layout contract broken: pool w{2*s} (N={L(s-1)}, {F} ch) fires {ps}x per "
                     f"inference, but conv w{2*s+1} needs {need} firings of 64 samples per channel")


def exact_edges(g):
    """Convert the direct graph to exact edges. The first layer and every later layer fired
    more than once per inference get the _xe kernels and a framer between them and their
    input; a layer fired once per inference sees the whole frame and keeps its kernels."""
    # ---- w1 -------------------------------------------------------------------------------
    m1 = re.findall(r"conv1d_w1_graph<(\d+),\s*\d+,\s*(\d+),\s*\d+,\s*(\d+),[^>]*>\s+(layer_w1_\d+);", g)
    if not m1: raise SystemExit("no conv1d_w1_graph layer found")
    NS1, SP1 = m1[0][0], m1[0][2]
    if any((x[0], x[2]) != (NS1, SP1) for x in m1): raise SystemExit("w1 instances disagree on NSAMP/NSPLIT")
    w1_inst = [x[3] for x in m1]
    g = g.replace("conv1d_w1_graph<", "conv1d_w1_xe_graph<")
    lines = [f"  connect<>(data_iq, {i}.data_iq);" for i in w1_inst]
    for ln in lines:
        if ln.strip() not in g: raise SystemExit(f"w1 input connection not found: {ln.strip()}")
    g = g.replace(lines[0].strip(), "connect<>(data_iq, fr_w1.data_i);\n    " +
                  "\n    ".join(f"connect<stream>(fr_w1.data_o, {i}.data_iq);" for i in w1_inst), 1)
    for ln in lines[1:]:
        g = g.replace("    " + ln.strip() + "\n", "", 1)
    members = [f"  framer_w1_graph<{NS1}, {SP1}> fr_w1;"]

    # ---- later conv layers ----------------------------------------------------------------
    lay = re.findall(r"conv1d_graph_template<(\d+),\s*(\d+),\s*\d+,\s*(\d+),\s*(\d+),[^>]*>\s+(layer_(w\d+)_\d+);", g)
    by = {}
    for NS, C, K, SP, inst, nm in lay:
        by.setdefault(nm, []).append((int(NS), int(C), int(SP), inst))
    for nm, insts in by.items():
        NS, C, SP = insts[0][:3]
        if any(x[:3] != (NS, C, SP) for x in insts): raise SystemExit(f"{nm}: instances disagree")
        if SP == 1:
            continue
        g = re.sub(rf"conv1d_graph_template<([^;]*?)>(\s+layer_{nm}_\d+;)", r"conv1d_xe_graph_template<\1>\2", g)
        pool = f"layer_w{int(nm[1:]) - 1}_0"
        Nin = 2 * NS                                   # the pool before halves Nin -> NS
        PS = pool_nsplit(Nin, C); BL = Nin // PS // 2; NB = PS
        if NB % SP: raise SystemExit(f"{nm}: pool firings {NB} not a multiple of conv firings {SP}")
        BPW = NB // SP
        if BL % 16 or BL < 16: raise SystemExit(f"{nm}: block length {BL} not a multiple of 16")
        members.append(f"  framer_blk_graph<{C}, {BL}, {NB}, {BPW}> fr_{nm};")
        pat = re.compile(rf"connect<stream> (net_{nm}_in_\d+) \({pool}\.data_o, (layer_{nm}_\d+)\.data_i\);")
        found = pat.findall(g)
        if len(found) != len(insts):
            raise SystemExit(f"{nm}: expected {len(insts)} stream connections from {pool}, found {len(found)} "
                     "(single-instance or window-fed layers are not handled)")
        g = pat.sub(lambda m: f"connect<stream> {m.group(1)} (fr_{nm}.data_o, {m.group(2)}.data_i);", g)
        first = f"connect<stream> {found[0][0]} (fr_{nm}.data_o"
        i = g.index(first)
        g = g[:i] + (f'static_assert({Nin} / decltype({pool})::NSPLIT / 2 == {BL}, '
                     f'"fr_{nm}: block length must equal one {pool} firing");\n    '
                     f"connect<stream>({pool}.data_o, fr_{nm}.data_i);\n    ") + g[i:]

    # ---- members, includes, header comment -----------------------------------------------
    anchor = "\n  radioml_top_graph( void ) {"
    if anchor not in g: raise SystemExit("graph constructor not found")
    g = g.replace(anchor, "\n  // ---- exact-edge framers (xe) ----\n" + "\n".join(members) + "\n" + anchor, 1)
    inc = '#include "conv1d_graph_template.h"\n'
    if inc not in g: raise SystemExit("include of conv1d_graph_template.h not found")
    g = g.replace(inc, inc + '#include "conv1d_w1_xe_graph.h"\n#include "conv1d_xe_graph_template.h"\n'
                             '#include "overlap_framer_graph.h"\n', 1)
    g = re.sub(r"(// radioml_top_graph\.h -- [^\n]*DIRECT convolution)", r"\1, EXACT firing edges (xe)", g, count=1)

    return g

rtp, inst, body, bind, loads, fwd, decl = [], [], [], [], [], [], []

def nway(nm, n, per, reps):
    """Merge tree of concat_nway kernels with at most --max-fanin inputs each, as many levels
    as needed. concat_nway needs equal input sizes, so each level splits its sources into
    equal groups: the largest divisor of the count that fits the fan-in. Sub-graphs are CLASS
    MEMBERS (inst list); only their connections go in the body. With a fan-in of 8, 24 inputs
    give 3 x 8 and a 3-way root, and 12 give 2 x 6 and a 2-way root."""
    F = a.max_fanin
    srcs, seg, lvl = [f"layer_{nm}_{i}.data_o" for i in range(n)], per, 0
    while len(srcs) > 1:
        cnt = len(srcs)
        m = max((d for d in range(2, min(F, cnt) + 1) if cnt % d == 0), default=None)
        if m is None:
            sys.exit(f"{nm}: {cnt} merge inputs cannot be split into equal groups of <= {F}")
        nxt = []
        for j in range(cnt // m):
            name = f"cat_{nm}" if cnt == m else f"cat_{nm}_L{lvl}_{j}"
            inst.append(f"  concat_nway_graph<{m}, {seg}, {reps}> {name};")
            for i in range(m):
                body.append(f"    connect<>({srcs[j*m + i]}, {name}.in[{i}]);")
            nxt.append(f"{name}.data_o")
        srcs, seg, lvl = nxt, seg * m, lvl + 1
    return srcs[0]

def tree(nm, n, per, reps=1):
    """binary concat tree over n instances each emitting `per` int16 per firing;
    falls back to n-way concats when n is not a power of two (or --concat nway)"""
    if n == 1: return f"layer_{nm}_0.data_o"
    if (n & (n - 1)) or a.concat == "nway":
        return nway(nm, n, per, reps)
    src, s_, lvl = [f"layer_{nm}_{i}.data_o" for i in range(n)], per, 1
    while len(src) > 1:
        nxt = []
        for j in range(0, len(src), 2):
            k = f"merge_{nm}_L{lvl}_{j//2}"
            body.append(f"""    kernel {k} = kernel::create_object<concat_template<{s_}>>();
    source({k}) = "concat_template.cpp"; runtime<ratio>({k}) = 0.1;
    dimensions({k}.in[0]) = {{ {s_} }}; dimensions({k}.in[1]) = {{ {s_} }}; dimensions({k}.out[0]) = {{ {2*s_} }};
    single_buffer({k}.in[0]); single_buffer({k}.in[1]); single_buffer({k}.out[0]);
    connect<>({src[j]}, {k}.in[0]); connect<>({src[j+1]}, {k}.in[1]);""")
            nxt.append(f"{k}.out[0]")
        src, s_, lvl = nxt, 2 * s_, lvl + 1
    return src[0]

def rtp_load(port_w, port_b, layer, fw, fb, nw="NWEIGHTS", nb="NBIASES"):
    loads.append(f"""  {{
    constexpr unsigned NW = decltype(aie_dut.dut.{layer})::{nw};
    constexpr unsigned NB = decltype(aie_dut.dut.{layer})::{nb};
    static int16_t w_arr[NW]; static int16_t b_arr[NB];
    read_file<int16_t, NW>("data/{fw}", w_arr);
    read_file<int16_t, NB>("data/{fb}", b_arr);
    aie_dut.update(aie_dut.{port_w}, w_arr, NW);
    aie_dut.update(aie_dut.{port_b}, b_arr, NB);
  }}""")

prev = "data_iq"          # port feeding the next stage
for s in range(7):
    K = KS[s]
    if K:
        nm = f"w{2*s+1}"; n = INST.get(nm, 1); oc = F // n; ns = NSPLIT(s); IN = 2 if s == 0 else F
        for i in range(n):
            rtp.append(f"  port<direction::in> weights_{nm}_{i}, biases_{nm}_{i};")
            decl.append(f"  port<direction::in> weights_{nm}_{i}, biases_{nm}_{i};")
            fwd.append(f"    connect<parameter>(weights_{nm}_{i}, dut.weights_{nm}_{i}); "
                       f"connect<parameter>(biases_{nm}_{i}, dut.biases_{nm}_{i});")
            if s == 0:
                inst.append(f"  conv1d_w1_graph<2048, {oc}, {K}, {oc*2*K}, 8, ACT_SHIFT_W1, 0> layer_{nm}_{i};")
                rtp_load(f"weights_{nm}_{i}", f"biases_{nm}_{i}", f"layer_{nm}_{i}",
                         f"{nm}_weights_{i}-rtp.txt", f"{nm}_biases_{i}-rtp.txt", "NUM_WEIGHTS", "NUM_BIASES")
            else:
                inst.append(f"  conv1d_graph_template<{L(s)}, {IN}, {oc}, {K}, {ns}, ACT_SHIFT_{nm.upper()}"
                            f"{', true' if a.double_buffer else ''}> layer_{nm}_{i};")
                rtp_load(f"weights_{nm}_{i}", f"biases_{nm}_{i}", f"layer_{nm}_{i}",
                         f"{nm}_weights_{i}-rtp.txt", f"{nm}_biases_{i}-rtp.txt")
            bind.append(f"    connect<parameter>(weights_{nm}_{i}, layer_{nm}_{i}.weights); "
                        f"connect<parameter>(biases_{nm}_{i}, layer_{nm}_{i}.biases);")
        port_in = "data_iq" if s == 0 else "data_i"
        body.append(f"\n    // ---- {nm}: {n} instance(s) of {oc} output channels, {ns} firing(s) per inference")
        for i in range(n):
            if s == 0:
                body.append(f"    connect<>({prev}, layer_{nm}_{i}.{port_in});")
            elif n > 1:
                body.append(f"    connect<stream> net_{nm}_in_{i} ({prev}, layer_{nm}_{i}.{port_in}); "
                            f"fifo_depth(net_{nm}_in_{i}) = 512;")
            else:
                body.append(f"    connect<> net_{nm}_in_{i} ({prev}, layer_{nm}_{i}.{port_in});   // window: no FIFO")
        per = oc * (L(s) // ns)
        prev = tree(nm, n, per, ns)
    # pooling (always)
    pl = f"w{2*s+2}"
    inst.append("  " + pool_decl(L(s), F, f"layer_{pl}_0"))
    body.append(f"    connect<> net_{pl}_in ({prev}, layer_{pl}_0.data_i);"
                + ("   // pool-only stage: no convolution before it" if not K else ""))
    prev = f"layer_{pl}_0.data_o"

FLAT = F * 8
body.append(f"\n    // ---- dense head: flatten {F} channels x 8 = {FLAT}")
body.append(f"    connect<> net_w16_in ({prev}, layer_w16_0.data_i);")
body.append("    connect<> net_w17_in (layer_w16_0.data_o, layer_w17_0.data_i);")
body.append("    connect<> net_w18_in (layer_w17_0.data_o, layer_w18_0.data_i);")
body.append("    connect<>(layer_w18_0.data_o, data_o);")
inst += ["  dense_w16_lut_graph layer_w16_0;", "  dense_w17_lut_graph layer_w17_0;", "  dense_w18_lut_graph layer_w18_0;"]
for p in ("weights_0_w16, weights_1_w16, biases_w16", "weights_w17, biases_w17", "weights_w18, biases_w18") + \
         ("lut_w16, lut_w17",):
    rtp.append(f"  port<direction::in> {p};"); decl.append(f"  port<direction::in> {p};")
rtp.append("  port<direction::in> lut_w18;"); decl.append("  port<direction::in> lut_w18;")
bind.append("    connect<parameter>(lut_w18, layer_w18_0.lut);")
fwd.append("    connect<parameter>(lut_w18, dut.lut_w18);")
loads.append("""  { // softmax table
    constexpr unsigned NL = decltype(aie_dut.dut.layer_w18_0)::NLUT;
    static int16_t l[NL];
    read_file<int16_t, NL>("data/w18_softmax_lut-rtp.txt", l);
    aie_dut.update(aie_dut.lut_w18, l, NL);
  }""")
bind.append("    connect<parameter>(lut_w16, layer_w16_0.lut); connect<parameter>(lut_w17, layer_w17_0.lut);")
fwd.append("    connect<parameter>(lut_w16, dut.lut_w16); connect<parameter>(lut_w17, dut.lut_w17);")
for _nm in ("w16", "w17"):
    loads.append(f"""  {{ // SELU table
    constexpr unsigned NL = decltype(aie_dut.dut.layer_{_nm}_0)::NLUT;
    static int16_t l[NL];
    read_file<int16_t, NL>("data/{_nm}_selu_lut-rtp.txt", l);
    aie_dut.update(aie_dut.lut_{_nm}, l, NL);
  }}""")
bind += ["    connect<parameter>(weights_0_w16, layer_w16_0.weights_0); connect<parameter>(weights_1_w16, layer_w16_0.weights_1);",
         "    connect<parameter>(biases_w16, layer_w16_0.biases);",
         "    connect<parameter>(weights_w17, layer_w17_0.weights); connect<parameter>(biases_w17, layer_w17_0.biases);",
         "    connect<parameter>(weights_w18, layer_w18_0.weights); connect<parameter>(biases_w18, layer_w18_0.biases);"]
fwd += ["    connect<parameter>(weights_0_w16, dut.weights_0_w16); connect<parameter>(weights_1_w16, dut.weights_1_w16); "
        "connect<parameter>(biases_w16, dut.biases_w16);",
        "    connect<parameter>(weights_w17, dut.weights_w17); connect<parameter>(biases_w17, dut.biases_w17);",
        "    connect<parameter>(weights_w18, dut.weights_w18); connect<parameter>(biases_w18, dut.biases_w18);"]
loads.append("""  {
    constexpr unsigned NW2 = decltype(aie_dut.dut.layer_w16_0)::NWEIGHTS / 2;
    constexpr unsigned NB  = decltype(aie_dut.dut.layer_w16_0)::NBIASES;
    static int16_t w0[NW2]; static int16_t w1[NW2]; static int16_t b_arr[NB];
    read_file<int16_t, NW2>("data/w16_0_weights-rtp.txt", w0);
    read_file<int16_t, NW2>("data/w16_1_weights-rtp.txt", w1);
    read_file<int16_t, NB >("data/w16_biases-rtp.txt",    b_arr);
    aie_dut.update(aie_dut.weights_0_w16, w0,   NW2);
    aie_dut.update(aie_dut.weights_1_w16, w1,   NW2);
    aie_dut.update(aie_dut.biases_w16,    b_arr, NB);
  }""")
rtp_load("weights_w17", "biases_w17", "layer_w17_0", "w17_weights-rtp.txt", "w17_biases-rtp.txt")
rtp_load("weights_w18", "biases_w18", "layer_w18_0", "w18_weights-rtp.txt", "w18_biases-rtp.txt")

tag = os.path.basename(a.run.rstrip("/"))
cfg = ", ".join(f"{nm}={INST.get(nm, 1)}" for _, nm in convs)
graph = f"""// radioml_top_graph.h -- {tag}: {F} filters, conv stages {[nm for _, nm in convs]}, DIRECT convolution
// GENERATED by gen_direct_graph.py from {tag}/arch.json. Instances: {cfg}.
// Pool-only stages carry no convolution. dense_w16 takes {FLAT} inputs (local header copy
// written by gen_vectors.py).
#pragma once

#include <adf.h>
#include "act_shifts_top.h"
#include "conv1d_w1_graph.h"
#include "conv1d_graph_template.h"
#include "max_pool1d_graph_template.h"
#include "dense_w16_lut_graph.h"
#include "dense_w17_lut_graph.h"
#include "dense_w18_lut_graph.h"
#include "concat_template.h"
#include "concat_nway_graph.h"

using namespace adf;

class radioml_top_graph : public graph {{
public:
  port<input>  data_iq;
  port<output> data_o;

  // ---- RTP ports -----------------------------------------------------
{chr(10).join(rtp)}

  // ---- layers ----------------------------------------------------------
{chr(10).join(inst)}

  radioml_top_graph( void ) {{
{chr(10).join(body)}

    // ---- RTP bindings ----------------------------------------------
{chr(10).join(bind)}
  }}
}};
"""
app = f"""// radioml_top_app.cpp -- {tag}, direct convolution. GENERATED by gen_direct_graph.py.
{"#define USE_PLIO 1" + chr(10) if a.io == "plio" else ""}#include <string>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <adf.h>

#include "act_shifts_top.h"
#include "read_file.h"
#include "radioml_top_graph.h"

using namespace adf;

class dut_graph : public graph {{
public:
  radioml_top_graph dut;

#if defined(USE_PLIO)
  input_plio  plio_in_data_iq;
  output_plio plio_out_data_o;
#else
  input_gmio  gmio_in_data_iq;
  output_gmio gmio_out_data_o;
#endif

{chr(10).join(decl)}

  dut_graph( void )
  {{
#if defined(USE_PLIO)
    plio_in_data_iq  = input_plio::create("plio_in_data_iq", plio_64_bits, "data/data_iq.txt");
    connect<>(plio_in_data_iq.out[0], dut.data_iq);
    plio_out_data_o  = output_plio::create("plio_out_data_o", plio_64_bits, "data/data_o.txt");
    connect<>(dut.data_o, plio_out_data_o.in[0]);
#else
    gmio_in_data_iq  = input_gmio::create("data_iq", 256, 100);
    connect<>(gmio_in_data_iq.out[0], dut.data_iq);
    gmio_out_data_o  = output_gmio::create("data_o", 256, 100);
    connect<>(dut.data_o, gmio_out_data_o.in[0]);
#endif

{chr(10).join(fwd)}
  }}
}};

dut_graph aie_dut;
static constexpr unsigned ITERATIONS = {a.iterations};

#if defined(__ADF_FRONTEND__) || defined(__AIESIM__) || defined(__X86SIM__)
int main(void)
{{
  aie_dut.init();

{chr(10).join(loads)}

  aie_dut.run(ITERATIONS);
  aie_dut.end();
  return 0;
}}
#endif
"""
if a.exact_edges:
    graph = exact_edges(graph)
os.makedirs(a.out, exist_ok=True)
open(os.path.join(a.out, "radioml_top_graph.h"), "w").write(graph)
open(os.path.join(a.out, "radioml_top_app.cpp"), "w").write(app)
def ncat(n):
    if n == 1: return 0
    if not (n & (n - 1)) and a.concat == "auto": return n - 1
    k, cnt = 0, n
    while cnt > 1:
        m = max(d for d in range(2, min(a.max_fanin, cnt) + 1) if cnt % d == 0)
        k += cnt // m; cnt //= m
    return k
nk = sum(INST.get(nm, 1) + ncat(INST.get(nm, 1)) for _, nm in convs) + 7 + 3
print(f"{tag}: {F} filters, {cfg}; ~{nk} kernels -> {a.out}/radioml_top_graph.h, radioml_top_app.cpp")