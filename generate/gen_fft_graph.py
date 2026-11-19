#!/usr/bin/env python3
"""
gen_fft_graph.py -- the all-FFT design of a trained network: radioml_top_graph.h and
radioml_top_app.cpp, with every convolution as an overlap-save FFT layer.

Run it in the design directory after gen_vectors.py --fft, which writes the transformed
weights (H shards) and data/<layer>_fft_shifts.h. Shard counts and block sizes are read from
those files, so the graph cannot disagree with the weights:

    GV_SUBSET=$RADIOML_DATA/calib.hdf5 python3 generate/gen_vectors.py --run networks/C4-24 --fft
    python3 generate/gen_fft_graph.py --run networks/C4-24 --variant async --out .

Per layer (the first layer has the w1 structure, the others the w3 structure):
  w1     : fft_frontend_w1 -> forward FFT -> spectrum_stream -> [S shards]
  others : [F frontends, stream multicast from the pool] -> forward FFTs
           -> concat_spectrum (or spectrum_stream when F = 1) -> [S shards]
  shard  : fft_pointwise_s -> inverse FFT -> fft_save_regroup (adds the bias)
  output : concat_nway over the shards, in groups of at most --max-fanin plus a root when
           S is larger, since a tile accepts at most 8 incoming DMA channels
Frontends F: the fewest dividing the channel count whose framed blocks fit 18 KB. Input
chunking (IN_NCHUNK) follows the pool before the layer; output chunking gives 128 samples per
firing, the layout the next pool expects (the same contract as the direct design).

Variants (--variant):
  sync             frontends and save kernels exchange whole inferences in buffers
  async-frontends  the frontends release each block to the forward FFT as soon as it is framed
  async            the save kernels also release each 128-sample chunk as soon as it is
                   complete; --sync-regroups-in keeps chosen layers' save kernels synchronous
The arithmetic is the same in all three, so their outputs are identical.
"""
import argparse, glob, json, math, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", default=".")
ap.add_argument("--iterations", type=int, default=4)
ap.add_argument("--spec-fifo", type=int, default=512,
                help="FIFO depth (32-bit words) on each spectrum broadcast to the pointwise shards. "
                     "At 512 no shard can buffer a whole block (w3: 1,536 words), so the broadcast "
                     "forces all shards into lockstep; >= one block lets them overlap reading and compute")
ap.add_argument("--frontends", action="append", default=[], metavar="LAYER=N",
                help="force a layer's frontend count, e.g. --frontends w3=4 (must divide the channels; "
                     "the spectrum merge takes 2-4). Default: fewest whose blocks fit 18 KB")
ap.add_argument("--regroup-db", action="store_true",
                help="synchronous variants: double-buffer the save kernels' input where two windows fit "
                     "in 8 KB; in C4-24 that is w3, w5 and w7, not w1")
ap.add_argument("--w1-front-db", action="store_true",
                help="sync variant: double-buffer the w1 frontend's output window (~10 KB, so ~20 KB as a pair), "
                     "letting the frontend frame inference n+1 while the forward FFT reads inference n")
ap.add_argument("--max-fanin", type=int, default=6,
                help="most inputs per concat kernel (default 6, as the direct designs' "
                     "--max-fanin). Each input arrives by DMA, and a tile reaches at most 8 incoming "
                     "DMA channels (2 in each of its 4 memory modules), so an 8-input concat needs all "
                     "four neighbouring modules to itself")
ap.add_argument("--stack", action="append", default=[], metavar="LAYER=BYTES",
                help="stack size of that layer's pointwise kernels, set from the top graph "
                     "(after fft_pointwise_s_graph's own setting, so it wins). The shared header "
                     "allots 4,352 B; w1 at NFFT 256 needs 13,408 B (Stack Overflow 77-22645). "
                     "Read the needs from Work/reports/report_stack.txt")
ap.add_argument("--variant", choices=("sync", "async-frontends", "async"), default="async",
                help="which kernels exchange data block by block (see the description above)")
ap.add_argument("--concat-two-groups", action="store_true",
                help="join more than 8 shards in exactly two groups of up to 8 (catA_<l>, catB_<l>) and "
                     "a 2-way root, as in the C4-24 and C3-24-K15 designs, whose pin files name these "
                     "kernels. Implies a fan-in of 8")
ap.add_argument("--sync-regroups-in", action="append", default=[], metavar="LAYER",
                help="async variant: keep the synchronous save kernels in this layer (repeatable). The "
                     "designs keep them in w1, whose asynchronous save kernels deadlock")
ap.add_argument("--fft-reps", action="store_true",
                help="set the repetition count of every DSP Library FFT kernel (blocks per inference) "
                     "explicitly, which the compiler cannot infer once one side of an FFT is an "
                     "asynchronous port")
ap.add_argument("--io", choices=("plio", "gmio"), default="plio",
                help="plio: file-fed ports for x86sim and aiesim; gmio: host-driven ports for the board")
ap.add_argument("--in-fifo", type=int, default=512,
                help="FIFO depth on each pool -> frontend input stream")
a = ap.parse_args()
SYNC_FRONTENDS = a.variant == "sync"
SYNC_REGROUPS = a.variant in ("sync", "async-frontends")
if a.sync_regroups_in and a.variant != "async":
    sys.exit("--sync-regroups-in applies to the async variant only")
if (a.regroup_db and not SYNC_REGROUPS) or (a.w1_front_db and not SYNC_FRONTENDS):
    print("note: --regroup-db and --w1-front-db apply only to synchronous frontends and save kernels")
# The dense layers take SELU and softmax from lookup tables, written by gen_vectors.py.
for _t in ("w16_selu", "w17_selu", "w18_softmax"):
    if not os.path.exists(os.path.join(a.out, "data", f"{_t}_lut-rtp.txt")):
        sys.exit(f"data/{_t}_lut-rtp.txt missing: run gen_vectors.py first")
arch = json.load(open(os.path.join(a.run, "arch.json")))
F, KS = arch["filters"], arch["kernels"]
L = lambda s: 1024 >> s

def pool_nsplit(N, C):
    c = max(1, math.ceil(N * C * 8 / 32768)); p = 1
    while p < c: p <<= 1
    return p

def plan_of(nm):
    hdr = os.path.join(a.out, "data", f"{nm}_fft_shifts.h")
    if not os.path.exists(hdr):
        sys.exit(f"{hdr} missing -- run gen_vectors.py --fft in {a.out} first")
    t = open(hdr).read()
    nfft = int(re.search(rf"NFFT_{nm.upper()}\s*=\s*(\d+)", t).group(1))
    S = len(glob.glob(os.path.join(a.out, "data", f"{nm}_hfft_*-rtp.txt")))
    return nfft, S

mem, body, ports, fwd, loads, incs = [], [], [], [], [], set()
kcount = 0
prev = "data_iq"
for s in range(7):
    K = KS[s]
    if K:
        nm = f"w{2*s+1}"; U = nm.upper(); N = L(s); IN = 2 if s == 0 else F
        NFFT, S = plan_of(nm)
        Lb = NFFT - (K - 1); NB = -(-N // Lb); OPS = F // S
        NCH = max(1, N // 128); CH = N // NCH; SEG = OPS * CH
        if F % S: sys.exit(f"{nm}: {F} channels not divisible by {S} shards")
        ports.append(f"  port<direction::in> hfft_{nm}[{S}], biases_{nm}[{S}];")
        mem.append(f"  // ---- {nm}: {IN}->{F} ch, {N} samples, K={K}, NFFT={NFFT} (L={Lb}, {NB} blocks), {S} shards x {OPS} ch")
        body.append(f"\n    // ======== {nm} (FFT) ========")
        if s == 0:
            FWD = IN * NFFT
            mem.append(f"  kernel front_{nm}, s2s_{nm};")
            mem.append(f"  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, NFFT_{U}, 1, SF_{U}, 1, 0, {FWD}> fwd_{nm};")
            reps = f"\n    repetition_count(fwd_{nm}.getKernels()[0]) = {NB};" if a.fft_reps else ""
            if SYNC_FRONTENDS:
                w1_out_sb = "" if a.w1_front_db else " single_buffer(front_" + nm + ".out[0]);"
                body.append(f"""    front_{nm} = kernel::create_object<fft_frontend_w1<{IN}, {N}, {K}, NFFT_{U}, {NB}>>();
    source(front_{nm}) = "fft_frontend_w1.cpp"; runtime<ratio>(front_{nm}) = 0.6; repetition_count(front_{nm}) = 1;
    connect<>({prev}, front_{nm}.in[0]); dimensions(front_{nm}.in[0]) = {{ {N * IN} }};
    connect<>(front_{nm}.out[0], fwd_{nm}.in[0]); dimensions(front_{nm}.out[0]) = {{ {NB * IN * NFFT} }};
    single_buffer(front_{nm}.in[0]);{w1_out_sb}{reps}""")
                incs.add("fft_frontend_w1.h")
            else:
                body.append(f"""    front_{nm} = kernel::create_object<fft_frontend_w1_async<{IN}, {N}, {K}, NFFT_{U}, {NB}>>();
    source(front_{nm}) = "fft_frontend_w1_async.cpp"; runtime<ratio>(front_{nm}) = 0.6; repetition_count(front_{nm}) = 1;
    connect<>({prev}, front_{nm}.in[0]); dimensions(front_{nm}.in[0]) = {{ {N * IN} }};
    // async output: one block per acquire, ping-pong, {NB} per inference
    connect<>(front_{nm}.out[0], fwd_{nm}.in[0]); dimensions(front_{nm}.out[0]) = {{ {IN * NFFT} }};
    single_buffer(front_{nm}.in[0]);{reps}""")
                incs.add("fft_frontend_w1_async.h")
            body.append(f"""    s2s_{nm} = kernel::create_object<spectrum_stream<{FWD}>>();
    source(s2s_{nm}) = "spectrum_stream.cpp"; runtime<ratio>(s2s_{nm}) = 0.2; repetition_count(s2s_{nm}) = {NB};
    connect<>(fwd_{nm}.out[0], s2s_{nm}.in[0]); dimensions(s2s_{nm}.in[0]) = {{ {FWD} }};""")
            spec = f"s2s_{nm}.out[0]"; kcount += 2 + 1
        else:
            FSO = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.frontends}
            if nm in FSO:
                FS = FSO[nm]
                if F % FS or not (1 <= FS <= 4):
                    sys.exit(f"{nm}: {FS} frontends must divide {F} and be 1-4 (spectrum merge limit)")
            else:
                FS = next(f for f in range(1, F + 1) if F % f == 0 and (F // f) * NB * NFFT * 4 <= 18432)
            ICH = F // FS; FWD = ICH * NFFT; INCH = pool_nsplit(L(s - 1), F)
            if (L(s - 1) // 2) % INCH or (L(s - 1) // 2 // INCH) % 16:
                sys.exit(f"{nm}: input chunking {INCH} does not give 16-aligned chunks")
            for f in range(FS):
                mem.append(f"  {'fft_frontend_ch_graph' if SYNC_FRONTENDS else 'fft_frontend_ch_async_graph'}<{ICH}, {f*ICH}, {F}, {N}, {K}, NFFT_{U}, {NB}, {INCH}> front_{nm}_{f};")
            mem.append(f"  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, NFFT_{U}, 1, SF_{U}, 1, 0, {FWD}> fwd_{nm}[{FS}];")
            body.append(f"    // input: stream multicast from the pool to {FS} frontend(s); each keeps its {ICH} channels")
            for f in range(FS):
                body.append(f"    connect<stream> nf_{nm}_{f} ({prev}, front_{nm}_{f}.data_i); fifo_depth(nf_{nm}_{f}) = {a.in_fifo};")
                body.append(f"    connect<>(front_{nm}_{f}.out_blocks, fwd_{nm}[{f}].in[0]);")
                if a.fft_reps:
                    body.append(f"    repetition_count(fwd_{nm}[{f}].getKernels()[0]) = {NB};")
            if FS > 1:
                mem.append(f"  concat_spectrum_graph<{FS}, {FWD}, {NB}> scat_{nm};")
                for f in range(FS):
                    body.append(f"    connect<>(fwd_{nm}[{f}].out[0], scat_{nm}.in[{f}]);")
                spec = f"scat_{nm}.out_spectra"; kcount += 2 * FS + 1
            else:
                mem.append(f"  kernel s2s_{nm};")
                body.append(f"""    s2s_{nm} = kernel::create_object<spectrum_stream<{FWD}>>();
    source(s2s_{nm}) = "spectrum_stream.cpp"; runtime<ratio>(s2s_{nm}) = 0.2; repetition_count(s2s_{nm}) = {NB};
    connect<>(fwd_{nm}[0].out[0], s2s_{nm}.in[0]); dimensions(s2s_{nm}.in[0]) = {{ {FWD} }};""")
                spec = f"s2s_{nm}.out[0]"; kcount += 3
        mem.append(f"  fft_pointwise_s_graph<{IN}, {OPS}, NFFT_{U}, {NB}, SM_{U}> mac_{nm}[{S}];")
        mem.append(f"  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, NFFT_{U}, 0, SI_{U}, 1, 0, {OPS * NFFT}> inv_{nm}[{S}];")
        if SYNC_REGROUPS or nm in a.sync_regroups_in:
            db = a.regroup_db and NB * OPS * NFFT * 4 <= 8192        # two input windows must fit
            mem.append(f"  fft_save_regroup_graph<{OPS}, {N}, {K}, NFFT_{U}, {NB}, {NCH}"
                       f"{', 0, true' if db else ''}> sav_{nm}[{S}];" + ("   // double-buffered" if db else ""))
        else:
            mem.append(f"  fft_save_regroup_async_graph<{OPS}, {N}, {K}, NFFT_{U}, {NB}, {NCH}> sav_{nm}[{S}];"
                       "   // async: block in, chunk out")
        STK = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.stack}
        stk = f"\n      stack_size(mac_{nm}[s].kk) = {STK[nm]};" if nm in STK else ""
        ireps = f"\n      repetition_count(inv_{nm}[s].getKernels()[0]) = {NB};" if a.fft_reps else ""
        body.append(f"""    for (unsigned s = 0; s < {S}; s++) {{
      connect<stream> nspec ({spec}, mac_{nm}[s].in_spectra); fifo_depth(nspec) = {a.spec_fifo};
      connect<parameter>(hfft_{nm}[s], mac_{nm}[s].hfft);
      connect<>(mac_{nm}[s].out_spectra, inv_{nm}[s].in[0]);{ireps}
      connect<>(inv_{nm}[s].out[0], sav_{nm}[s].in_blocks);
      connect<parameter>(biases_{nm}[s], sav_{nm}[s].biases);{stk}
    }}""")
        kcount += 3 * S
        # output concat: one n-way kernel, or groups of at most FAN shards joined by a root
        FAN = 8 if a.concat_two_groups else a.max_fanin
        if a.concat_two_groups and S > 8:
            G = next(g for g in range(2, S + 1) if S % g == 0 and S // g <= 8)
            if G != 2: sys.exit(f"{nm}: --concat-two-groups: {S} shards need {G} concat groups; only 2 are supported")
            H_ = S // 2
            mem.append(f"  concat_nway_graph<{H_}, {SEG}, {NCH}> catA_{nm}, catB_{nm};")
            mem.append(f"  concat_nway_graph<2, {H_ * SEG}, {NCH}> root_{nm};")
            body.append(f"""    for (unsigned s = 0; s < {S}; s++)
      connect<>(sav_{nm}[s].data_o, (s < {H_}) ? catA_{nm}.in[s] : catB_{nm}.in[s - {H_}]);
    connect<>(catA_{nm}.data_o, root_{nm}.in[0]); connect<>(catB_{nm}.data_o, root_{nm}.in[1]);""")
            out = f"root_{nm}.data_o"; kcount += 3
        elif S <= FAN:
            mem.append(f"  concat_nway_graph<{S}, {SEG}, {NCH}> cat_{nm};")
            body.append(f"    for (unsigned s = 0; s < {S}; s++) connect<>(sav_{nm}[s].data_o, cat_{nm}.in[s]);")
            out = f"cat_{nm}.data_o"; kcount += 1
        else:
            G = next(g for g in range(2, S + 1) if S % g == 0 and S // g <= FAN)
            if G > FAN: sys.exit(f"{nm}: {S} shards need {G} concat groups; the root takes at most {FAN}")
            H_ = S // G
            # The root is a vectorised concat_nway: a scalar concat_template root moved 12,288
            # values per inference at about 7 instructions each and set the interval at ~70 us.
            mem.append(f"  concat_nway_graph<{H_}, {SEG}, {NCH}> grp_{nm}[{G}];")
            mem.append(f"  concat_nway_graph<{G}, {H_ * SEG}, {NCH}> root_{nm};")
            body.append(f"""    for (unsigned s = 0; s < {S}; s++)
      connect<>(sav_{nm}[s].data_o, grp_{nm}[s / {H_}].in[s % {H_}]);
    for (unsigned g = 0; g < {G}; g++) connect<>(grp_{nm}[g].data_o, root_{nm}.in[g]);""")
            out = f"root_{nm}.data_o"; kcount += G + 1
        incs.add(f"{nm}_fft_shifts.h")
        fwd.append(f"""    for (unsigned s = 0; s < {S}; s++) {{
      connect<parameter>(hfft_{nm}[s], dut.hfft_{nm}[s]); connect<parameter>(biases_{nm}[s], dut.biases_{nm}[s]);
    }}""")
        loads.append(f"""  {{ // {nm}: {S} shards of {OPS} output channels; biases sliced from the layer's master file
    static int16_t b_all[{F}];
    std::ifstream fb("data/{nm}_biases-rtp.txt");
    if (!fb) {{ std::cerr << "MISSING data/{nm}_biases-rtp.txt\\n"; return 1; }}
    for (unsigned i = 0; i < {F}; i++) fb >> b_all[i];
    for (unsigned s = 0; s < {S}; s++) {{
      constexpr unsigned NH = {OPS * IN * NFFT};              // cint16 per shard
      static cint16 h[NH];
      std::ifstream f("data/{nm}_hfft_" + std::to_string(s) + "-rtp.txt");
      if (!f) {{ std::cerr << "MISSING data/{nm}_hfft_" << s << "-rtp.txt\\n"; return 1; }}
      for (unsigned i = 0; i < NH; i++) {{ f >> h[i].real; f >> h[i].imag; }}
      aie_dut.update(aie_dut.hfft_{nm}[s], h, NH);
      static int16_t b[{OPS}];
      for (unsigned i = 0; i < {OPS}; i++) b[i] = b_all[s * {OPS} + i];
      aie_dut.update(aie_dut.biases_{nm}[s], b, {OPS});
    }}
  }}""")
        prev = out
    pl = f"w{2*s+2}"
    mem.append(f"  max_pool1d_graph_template<{L(s)}, {F}> layer_{pl}_0;")
    body.append(f"    connect<> net_{pl}_in ({prev}, layer_{pl}_0.data_i);" + ("   // pool-only stage" if not K else ""))
    prev = f"layer_{pl}_0.data_o"; kcount += 1

FLAT = F * 8
mem += ["  dense_w16_lut_graph layer_w16_0;", "  dense_w17_lut_graph layer_w17_0;", "  dense_w18_lut_graph layer_w18_0;"]
kcount += 3
body += [f"\n    // ======== dense head: {FLAT} inputs ========",
         f"    connect<> net_w16_in ({prev}, layer_w16_0.data_i);",
         "    connect<> net_w17_in (layer_w16_0.data_o, layer_w17_0.data_i);",
         "    connect<> net_w18_in (layer_w17_0.data_o, layer_w18_0.data_i);",
         "    connect<>(layer_w18_0.data_o, data_o);",
         "    connect<parameter>(weights_0_w16, layer_w16_0.weights_0); connect<parameter>(weights_1_w16, layer_w16_0.weights_1);",
         "    connect<parameter>(biases_w16, layer_w16_0.biases);",
         "    connect<parameter>(weights_w17, layer_w17_0.weights); connect<parameter>(biases_w17, layer_w17_0.biases);",
         "    connect<parameter>(weights_w18, layer_w18_0.weights); connect<parameter>(biases_w18, layer_w18_0.biases);"]
ports += ["  port<direction::in> weights_0_w16, weights_1_w16, biases_w16;",
          "  port<direction::in> weights_w17, biases_w17;", "  port<direction::in> weights_w18, biases_w18;"] + \
         ["  port<direction::in> lut_w16, lut_w17;"]
ports.append("  port<direction::in> lut_w18;")
body.append("    connect<parameter>(lut_w18, layer_w18_0.lut);")
fwd.append("    connect<parameter>(lut_w18, dut.lut_w18);")
loads.append("""  { // softmax table
    constexpr unsigned NL = decltype(aie_dut.dut.layer_w18_0)::NLUT;
    static int16_t l[NL];
    read_file<int16_t, NL>("data/w18_softmax_lut-rtp.txt", l);
    aie_dut.update(aie_dut.lut_w18, l, NL);
  }""")
body.append("    connect<parameter>(lut_w16, layer_w16_0.lut); connect<parameter>(lut_w17, layer_w17_0.lut);")
fwd.append("    connect<parameter>(lut_w16, dut.lut_w16); connect<parameter>(lut_w17, dut.lut_w17);")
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
    aie_dut.update(aie_dut.weights_0_w16, w0, NW2); aie_dut.update(aie_dut.weights_1_w16, w1, NW2);
    aie_dut.update(aie_dut.biases_w16, b_arr, NB);
  }""")
for _nm in ("w16", "w17"):
    loads.append(f"""  {{ // SELU table
    constexpr unsigned NL = decltype(aie_dut.dut.layer_{_nm}_0)::NLUT;
    static int16_t l[NL];
    read_file<int16_t, NL>("data/{_nm}_selu_lut-rtp.txt", l);
    aie_dut.update(aie_dut.lut_{_nm}, l, NL);
  }}""")
for d in ("w17", "w18"):
    loads.append(f"""  {{
    constexpr unsigned NW = decltype(aie_dut.dut.layer_{d}_0)::NWEIGHTS;
    constexpr unsigned NB = decltype(aie_dut.dut.layer_{d}_0)::NBIASES;
    static int16_t w_arr[NW]; static int16_t b_arr[NB];
    read_file<int16_t, NW>("data/{d}_weights-rtp.txt", w_arr);
    read_file<int16_t, NB>("data/{d}_biases-rtp.txt",  b_arr);
    aie_dut.update(aie_dut.weights_{d}, w_arr, NW); aie_dut.update(aie_dut.biases_{d}, b_arr, NB);
  }}""")

tag = os.path.basename(a.run.rstrip("/"))
inc_lines = "\n".join(f'#include "{h}"' for h in sorted(incs))
ASYNC_FRONT_INC = "" if SYNC_FRONTENDS else '\n#include "fft_frontend_ch_async_graph.h"'
ASYNC_SAVE_INC = "" if SYNC_REGROUPS else '\n#include "fft_save_regroup_async_graph.h"'
graph = f"""// radioml_top_graph.h -- {tag}: {F} filters, ALL convolutions as overlap-save FFT layers.
// GENERATED by gen_fft_graph.py ({a.variant}) from {tag}/arch.json and data/*_fft_shifts.h. ~{kcount} kernels.
// Shift constants come from data/<layer>_fft_shifts.h: build with --include=./data and keep
// no other copy (a stale one wins silently).
#pragma once
#include <adf.h>
#include "fft_ifft_dit_1ch_graph.hpp"
#include "fft_frontend_ch_graph.h"{ASYNC_FRONT_INC}
#include "concat_spectrum_graph.h"
#include "fft_pointwise_s_graph.h"
#include "fft_save_regroup_graph.h"{ASYNC_SAVE_INC}
#include "concat_nway_graph.h"
#include "concat_template.h"
#include "spectrum_stream.h"
#include "max_pool1d_graph_template.h"
#include "dense_w16_lut_graph.h"
#include "dense_w17_lut_graph.h"
#include "dense_w18_lut_graph.h"
#include "act_shifts_top.h"
{inc_lines}

using namespace adf;
namespace dsplib = xf::dsp::aie::fft::dit_1ch;

class radioml_top_graph : public graph {{
public:
  port<input>  data_iq;
  port<output> data_o;
{chr(10).join(ports)}

{chr(10).join(mem)}

  radioml_top_graph( void ) {{
{chr(10).join(body)}
  }}
}};
"""
app = f"""// radioml_top_app.cpp -- {tag}, ALL-FFT convolution ({a.variant}). GENERATED by gen_fft_graph.py.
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
{chr(10).join(ports)}

  dut_graph( void ) {{
#if defined(USE_PLIO)
    plio_in_data_iq = input_plio::create("plio_in_data_iq", plio_64_bits, "data/data_iq.txt");
    connect<>(plio_in_data_iq.out[0], dut.data_iq);
    plio_out_data_o = output_plio::create("plio_out_data_o", plio_64_bits, "data/data_o.txt");
    connect<>(dut.data_o, plio_out_data_o.in[0]);
#else
    gmio_in_data_iq = input_gmio::create("data_iq", 256, 100);
    connect<>(gmio_in_data_iq.out[0], dut.data_iq);
    gmio_out_data_o = output_gmio::create("data_o", 256, 100);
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
open(os.path.join(a.out, "radioml_top_graph.h"), "w").write(graph)
open(os.path.join(a.out, "radioml_top_app.cpp"), "w").write(app)
print(f"{tag}: all-FFT, ~{kcount} kernels -> {a.out}/radioml_top_graph.h, radioml_top_app.cpp")
