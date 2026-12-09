#!/usr/bin/env python3
"""
gen_vectors.py -- weights, biases, shifts, lookup tables and test vectors of a trained
network (networks/<name>), for one design.

Run it in the design directory; it writes data/, act_shifts_top.h, arch_top.h and the
design's copies of the dense headers:

    # direct design: per-instance weight shards for this division
    GV_SUBSET=$RADIOML_DATA/calib.hdf5 python3 generate/gen_vectors.py \
        --run networks/C4-24 --instances '{"w1":2,"w3":24,"w5":12,"w7":6}'
    # FFT design: also the transformed weights (H shards) and the shift headers
    GV_SUBSET=$RADIOML_DATA/calib.hdf5 python3 generate/gen_vectors.py --run networks/C4-24 --fft

The calibration is quant_eval.calibrate() itself, so the shifts, biases and FFT block sizes
of a design are exactly those the integer model used when it scored the network.
  * the architecture comes from arch.json: filter count, convolution stages, kernel sizes
  * the weights come from weights/*_f32.npy, so TensorFlow is not needed
  * convolutions round half away from zero, as the AIE kernels do
  * dense_w16 takes filters x 8 inputs
  * --fft writes <layer>_hfft_<s>-rtp.txt and <layer>_fft_shifts.h for every convolution
  * --fft --nfft full --fft-layout cascade writes, instead of the shards, the transformed
    weights of each pointwise kernel of a full-convolution layer (gen_fft_graph.py --variant
    full): <layer>_hcas_<c>_<g>-rtp.txt, input channel c, output group g, [o][bin]
"""
import argparse, glob, json, math, os, re, sys
import numpy as np, h5py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import quant_eval as Q

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="networks/<name>: arch.json and weights/ from train.py")
ap.add_argument("--instances", default="{}", help='JSON, e.g. {"w1":2,"w3":4}; default 1 each')
ap.add_argument("--fft", action="store_true", help="also write FFT H shards and shift headers")
ap.add_argument("--fft-shards", default="{}", help='JSON per layer; default: fewest shards '
                                                   'with <= 16 KB of H AND <= 18 KB of regroup buffer each')
ap.add_argument("--nfft", default="auto", help="'auto' (overlap-save), a number, or 'full' (one block)")
ap.add_argument("--fft-layout", choices=("shards", "cascade"), default="shards",
                help="shards: H split by output channel for fft_pointwise_s; cascade: H split by "
                     "input channel and output group for the cascade chains of --variant full "
                     "(needs one block per channel, --nfft full)")
ap.add_argument("--fft-og", action="append", default=[], metavar="LAYER=N",
                help="cascade layout: output channels per chain in a layer. Default: the most "
                     "whose transformed weights fit 16 KB per kernel (NFFT * N * 4 B)")
ap.add_argument("--nfft-layer", action="append", default=[], metavar="LAYER=NFFT")
ap.add_argument("--headroom", type=int, default=0)
ap.add_argument("--dense-src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"),
                help="folder holding dense_w16/, dense_w17/ and dense_w18/")
a = ap.parse_args()

D = os.environ.get("RADIOML_DATA", ".")
subset = os.environ.get("GV_SUBSET", os.path.join(D, "calib.hdf5"))
arch = json.load(open(os.path.join(a.run, "arch.json")))
F, DH = arch["filters"], arch["dense"]
INST = json.loads(a.instances); SHARDS = json.loads(a.fft_shards)

# ---------------------------------------------------------------- weights (no TF)
def wload(name):
    base = os.path.join(a.run, "weights", name)
    return (np.load(base + "_weights_f32.npy").astype(np.float64),
            np.load(base + "_bias_f32.npy").astype(np.float64))
stages = []
for s, K in enumerate(arch["kernels"]):
    if K:
        w, b = wload(f"conv1D_w{2*s+1}")
        stages.append(dict(name=f"w{2*s+1}", K=K, w=w, b=b))
    else:
        stages.append(dict(name=f"pool{s}", K=0))
dense = [wload(n) for n in ("dense_w16", "dense_w17", "dense_w18")]
FLAT = F * 8
assert dense[0][0].shape[0] == FLAT, f"dense_w16 input {dense[0][0].shape[0]} != {FLAT}"

# ---------------------------------------------------------------- calibration frames
with h5py.File(subset, "r") as f:
    n = int(os.environ.get("GV_NITER", f["X"].shape[0]))
    X = f["X"][:n].astype(np.float64)
N = len(X)
print(f"{a.run}: filters {F}, kernels {arch['kernels']}, dense {DH}; "
      f"calibrating on {N} frames of {subset}")

nfl = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.nfft_layer}
sc_in, plan, dplan = Q.calibrate(stages, dense, X, a.nfft, a.headroom, nfl)

# ---------------------------------------------------------------- direct chain
os.makedirs("data", exist_ok=True)
q_in = np.clip(np.round(X / sc_in), Q.I16MIN, Q.I16MAX).astype(np.int64)
cur = q_in
print("\nper-layer (direct chain, round half away from zero as the AIE kernels):")
for p in plan:
    if p["kind"] == "conv":
        y = np.maximum(Q.sat(Q.rshift_sym(Q.conv_acc(cur, p["w_q"]), p["ACT"]) + p["b_q"]), 0)
        f_ = p["fft"]
        print(f"  {p['name']:>4s} K={p['K']:<2d} IN={p['IN']:<2d} T={p['T']:<5d} ACT_SHIFT={p['ACT']:<2d} "
              f"| FFT NFFT={f_['NFFT']} HS={f_['HS']} SF={f_['SF']} SM={f_['SM']} SI={f_['SI']}")
        cur = y
    cur = Q.maxpool(cur)
flat = cur.reshape(N, -1)                              # Keras order: time-major
pred_int = None
for i, d in enumerate(dplan):
    acc = flat @ d["w_q"]; pre = Q.sat((acc >> d["ACT"]) + d["b_q"])
    if i < 2:
        s_ = pre.astype(np.float64) * d["sc"]
        s_ = np.where(s_ >= 0, Q.SELU_S * s_, Q.SELU_S * Q.SELU_A * (np.exp(np.clip(s_, -20, 0)) - 1))
        flat = np.clip(np.round(s_ / d["sc"]), Q.I16MIN, Q.I16MAX).astype(np.int64)
    else:
        pred_int = np.argmax(pre, 1)
for nm, d in zip(("w16", "w17", "w18"), dplan):
    print(f"  {nm:>4s} ACT_SHIFT={d['ACT']:<2d} SCALE_ACT={d['sc']:.4e}")

# reference: the float network, with its float softmax
def float_probs(Xf):
    cur = Xf
    for st in stages:
        if st["K"]:
            p = st["K"] // 2; T = cur.shape[1]; xp = np.pad(cur, ((0, 0), (p, p), (0, 0)))
            cur = np.maximum(sum(np.tensordot(xp[:, k:k+T], st["w"][k], axes=([2], [0]))
                                 for k in range(st["K"])) + st["b"], 0)
        cur = Q.maxpool(cur)
    z = cur.reshape(len(cur), -1)
    for i, (w, b) in enumerate(dense):
        z = z @ w + b
        if i < 2: z = np.where(z >= 0, Q.SELU_S * z, Q.SELU_S * Q.SELU_A * (np.exp(np.minimum(z, 0)) - 1))
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)
probs = float_probs(X)
print(f"\nint16 direct argmax vs float: {100*np.mean(np.argmax(probs,1) == pred_int):.1f}% of {N}")
# Per-frame predictions of the numpy models, for compare_radioml_top.py: the AIE output
# should match the int16 model of its own implementation almost exactly, which is a far
# tighter check than agreement with float.
np.savetxt("data/pred_float.txt", np.argmax(probs, 1), fmt="%d")
np.savetxt("data/pred_direct.txt", pred_int, fmt="%d")

# ---------------------------------------------------------------- data files
np.savetxt("data/data_iq.txt", q_in.reshape(-1, 4), fmt="%d %d %d %d")
np.savetxt("data/data_o.txt", np.clip(np.round(probs * 32767), 0, 32767).astype(np.int64).reshape(-1, 4),
           fmt="%d %d %d %d")
# Portable paths: the subset through $RADIOML_DATA when it lies there, the network by its
# folder under the repository.
_rd = os.environ.get("RADIOML_DATA")
_sub = os.path.abspath(subset)
if _rd and os.path.dirname(_sub) == os.path.abspath(_rd):
    _sub = "$RADIOML_DATA/" + os.path.basename(_sub)
open("data/calib.json", "w").write(json.dumps(
    {"sc_iq": sc_in, "subset": _sub, "n_frames": N,
     "run": "networks/" + os.path.basename(os.path.abspath(a.run))}, indent=2) + "\n")

def save(path, arr): np.savetxt(path, np.asarray(arr).astype(np.int64).reshape(-1, 1), fmt="%d")

# Remove shards from any previous split first: a stale w3_weights_11 next to a fresh 8-way
# set is harmless, but a graph built for one split reading shards cut for another loads
# garbage weights silently (read_file does not check file length).
import glob
for p in plan:
    if p["kind"] == "conv":
        for old in glob.glob(f"data/{p['name']}_weights_[0-9]*-rtp.txt") + glob.glob(f"data/{p['name']}_biases_[0-9]*-rtp.txt"):
            os.remove(old)
json.dump({p["name"]: INST.get(p["name"], 1) for p in plan if p["kind"] == "conv"},
          open("data/instances.json", "w"))
print("\nRTP files (masters + per-instance shards; layout [Co][Ci][K] for every conv):")
for p in plan:
    if p["kind"] != "conv": continue
    nm = p["name"]; packed = p["w_q"].transpose(2, 1, 0).flatten()      # (Co, Ci, K)
    save(f"data/{nm}_weights-rtp.txt", packed); save(f"data/{nm}_biases-rtp.txt", p["b_q"])
    k = INST.get(nm, 1)
    if F % k: sys.exit(f"{nm}: {F} output channels not divisible by {k} instances")
    for i, (ws, bs) in enumerate(zip(np.split(packed, k), np.split(p["b_q"], k))):
        save(f"data/{nm}_weights_{i}-rtp.txt", ws); save(f"data/{nm}_biases_{i}-rtp.txt", bs)
    print(f"  {nm:>4s}: {k} instance(s), NWEIGHTS={packed.size//k} NBIASES={F//k} per instance")

def pack_cyclic_sg16(w_q, n_in, n_out):
    res = np.empty(n_in * n_out, dtype=np.int64)
    for sg in range(n_out // 16):
        tmp = w_q[:, sg*16:(sg+1)*16].T
        for i in range(n_in):
            res[sg*n_in*16 + i*16: sg*n_in*16 + i*16 + 16] = np.diag(np.roll(tmp, -i, axis=1))
    return res
# Row order of dense_w16 must match the order the AIE actually delivers the flattened
# features in. Keras (and the numpy model) flatten time-major: row t*F + k.
# On the AIE, the LAST convolution runs in C = L/128 firings of 128 samples per channel and
# emits each firing node-major ([F][128]). A following CONVOLUTION would reassemble the
# chunks (its s0/s1 read), but POOLS do not reorder: they pair neighbours within each
# channel's run. So when only pools follow the last conv, the flatten arrives CHUNK-MAJOR:
# row (c, k, t') = c*(F*T/C) + k*(T/C) + t', with t = c*(T/C) + t'.  C = 1 (C4-24: last conv
# w7 at 128 samples) gives plain node-major; C = 2 for C3-24-K15 (last conv w5
# at 256 samples). Without this, dense_w16 multiplies every feature by the wrong weight.
import math as _m
_conv_stages = [st for st, k in enumerate(arch["kernels"]) if k]
_s_last = _conv_stages[-1]
_L_last = 1024 >> _s_last
C_CHUNK = max(1, _L_last // 128)
_c = max(1, _m.ceil(_L_last * F * 8 / 32768)); _pool_ns = 1
while _pool_ns < _c: _pool_ns <<= 1
_pool_ns = max(_pool_ns, _L_last // 128)      # the graphs raise the pool to one firing per chunk
if _pool_ns != C_CHUNK:
    sys.exit(f"layout: the pool after the last conv fires {_pool_ns}x but the conv emits {C_CHUNK} chunks")
T_FLAT = 8
if T_FLAT % C_CHUNK:
    sys.exit(f"layout: {C_CHUNK} chunks do not divide the final {T_FLAT} samples")
w16nm = (dplan[0]["w_q"].reshape(C_CHUNK, T_FLAT // C_CHUNK, F, DH)
         .transpose(0, 2, 1, 3).reshape(FLAT, DH))
print(f"\ndense_w16 row order: {'node-major' if C_CHUNK == 1 else f'chunk-major, {C_CHUNK} chunks'} "
      f"(last conv w{2*_s_last+1} at {_L_last} samples)")
half = DH // 2
save("data/w16_0_weights-rtp.txt", pack_cyclic_sg16(w16nm[:, :half], FLAT, half))
save("data/w16_1_weights-rtp.txt", pack_cyclic_sg16(w16nm[:, half:], FLAT, half))
save("data/w16_biases-rtp.txt", dplan[0]["b_q"])
save("data/w17_weights-rtp.txt", pack_cyclic_sg16(dplan[1]["w_q"], DH, DH))
save("data/w17_biases-rtp.txt", dplan[1]["b_q"])
save("data/w18_weights-rtp.txt", dplan[2]["w_q"].T.flatten())
save("data/w18_biases-rtp.txt", dplan[2]["b_q"])
print(f"  dense: w16 {FLAT}x{DH} (two banks of {FLAT}x{half}), w17 {DH}x{DH}, w18 {DH}x24")

# ---------------------------------------------------------------- headers
convs = [p for p in plan if p["kind"] == "conv"]
with open("act_shifts_top.h", "w") as f:
    f.write("#pragma once\n// generated by gen_vectors.py\n\n")
    for p in convs:
        f.write(f"static constexpr int ACT_SHIFT_{p['name'].upper()} = {p['ACT']};\n")
    for nm, d in zip(("W16", "W17", "W18"), dplan):
        f.write(f"static constexpr int ACT_SHIFT_{nm} = {d['ACT']};\n")
    f.write("\n")
    for nm, d in zip(("W16", "W17", "W18"), dplan):
        f.write(f"static constexpr float SCALE_ACT_{nm} = {d['sc']:.10e}f;\n")
with open("arch_top.h", "w") as f:
    f.write("#pragma once\n// generated by gen_vectors.py -- architecture of " + os.path.basename(a.run.rstrip('/')) + "\n")
    f.write(f"static constexpr unsigned NET_FILTERS = {F};\nstatic constexpr unsigned NET_FLAT    = {FLAT};\n"
            f"static constexpr unsigned NET_DENSE   = {DH};\n")
    f.write("// conv stages: " + ", ".join(f"{p['name']}(K={p['K']})" for p in convs) + "; other stages pool only\n")
# ---- SELU lookup tables for dense_w16_lut / dense_w17_lut -------------------------------
# The table reproduces float32 SELU of the negative inputs bit for bit: float32 constants,
# a fixed order of operations, round-half-away. It stops once the output has settled to its
# limit (the last entry then covers every larger negative input), rounded up to 16 entries.
def selu_table(sc):
    f32 = np.float32
    SS, SA = f32(Q.SELU_S), f32(Q.SELU_A)
    s_ = f32(sc); inv = f32(1.0) / s_
    k = np.arange(1, 32769)
    x = (-k).astype(f32) * s_
    y = ((SS * SA) * (np.exp(x, dtype=f32) - f32(1.0))).astype(f32)
    yq = (y * inv).astype(f32)
    yi = np.clip(np.trunc(yq - f32(0.5)), -32768, 32767).astype(np.int64)     # yq < 0 here
    change = np.nonzero(yi != yi[-1])[0]
    n = (change[-1] + 2) if len(change) else 1
    return yi[: -(-n // 16) * 16]

print("\nSELU tables (dense_w16_lut / dense_w17_lut):")
SELU_LUT_MAX = 8192        # 4 KB of int16: fits beside the layer's weights in a 32 KB tile
for nm, d in zip(("w16", "w17"), dplan[:2]):
    tab = selu_table(d["sc"])
    stale = f"data/{nm}_selu_lut-rtp.txt"
    if len(tab) > SELU_LUT_MAX:
        # A small scale means SELU never settles within int16, so the table would need up to
        # 32,768 entries (64 KB). Write none: the graph generators then stop, as the dense
        # layers of this network do not fit a tile.
        if os.path.exists(stale): os.remove(stale)
        print(f"  {nm}: SCALE_ACT {d['sc']:.4e} needs {len(tab)} entries (> {SELU_LUT_MAX}): "
              f"NO table written: the dense layer does not fit a tile with it")
        continue
    save(stale, tab)
    print(f"  {nm}: SCALE_ACT {d['sc']:.4e} -> {len(tab)} entries ({2*len(tab)} B), limit {tab[-1]}")
    src = os.path.join(a.dense_src, f"dense_{nm}", f"dense_{nm}_lut_graph.h")
    if not os.path.isfile(src):
        print(f"  (no {src}: copy dense_{nm}_lut_graph.h there to build with the table)")
        continue
    txt = open(src).read()
    txt = re.sub(r'^\s*#\s*include\s+"act_shift\.h"\s*\n', '', txt, flags=re.MULTILINE)
    txt = re.sub(r'\bACT_SHIFT\b', str(d["ACT"]), txt)
    txt, k1 = re.subn(r'(static\s+constexpr\s+unsigned\s+NLUT\s*=\s*)\d+', rf'\g<1>{len(tab)}', txt, count=1)
    if nm == "w16":
        txt, k2 = re.subn(r'(static\s+constexpr\s+unsigned\s+NSAMP\s*=\s*)\d+', rf'\g<1>{FLAT}', txt, count=1)
    if not k1: print(f"WARNING: could not set NLUT in the local dense_{nm}_lut_graph.h")
    open(f"dense_{nm}_lut_graph.h", "w").write(f"// Local copy generated by gen_vectors.py.\n\n{txt}")

# ---- softmax lookup table for dense_w18_lut ------------------------------------------------
# lut[d] = round(32767 * exp(-s * d)) for the distance d = max_logit - logit, with s the
# layer's output scale. It ends where the value rounds to 0.
SOFTMAX_LUT_MAX = 8192     # 16 KB: fits beside w18's 3 KB of weights
s18 = dplan[2]["sc"]
dd = np.arange(0, 65536)
e18 = np.round(32767.0 * np.exp(-s18 * dd)).astype(np.int64)
n18 = -(-(int(np.nonzero(e18)[0][-1]) + 1) // 16) * 16
sm_file = "data/w18_softmax_lut-rtp.txt"
print("\nsoftmax table (dense_w18_lut):")
if n18 > SOFTMAX_LUT_MAX:
    if os.path.exists(sm_file): os.remove(sm_file)
    print(f"  w18: SCALE_ACT {s18:.4e} needs {n18} entries (> {SOFTMAX_LUT_MAX}): NO table written -- "
          f"the dense layer does not fit a tile with it")
else:
    save(sm_file, e18[:n18])
    print(f"  w18: SCALE_ACT {s18:.4e} -> {n18} entries ({2*n18} B)")
    src = os.path.join(a.dense_src, "dense_w18", "dense_w18_lut_graph.h")
    if os.path.isfile(src):
        txt = open(src).read()
        txt = re.sub(r'^\s*#\s*include\s+"act_shift\.h"\s*\n', '', txt, flags=re.MULTILINE)
        txt = re.sub(r'\bACT_SHIFT\b', str(dplan[2]["ACT"]), txt)
        txt, k = re.subn(r'(static\s+constexpr\s+unsigned\s+NLUT\s*=\s*)\d+', rf'\g<1>{n18}', txt, count=1)
        if not k: print("WARNING: could not set NLUT in the local dense_w18_lut_graph.h")
        open("dense_w18_lut_graph.h", "w").write(f"// Local copy generated by gen_vectors.py.\n\n{txt}")
    else:
        print(f"  (no {src}: copy dense_w18_lut_graph.h there to build with the table)")

if DH != 64:
    print(f"\nNOTE: dense width {DH} != 64 -- dense_w17/w18 graphs hard-code 64 and need editing.")

# ---------------------------------------------------------------- FFT artefacts
if a.fft:
    pred_fft = np.concatenate([Q.int_forward(X[i:i+64], sc_in, plan, dplan, "fft")
                               for i in range(0, N, 64)])
    np.savetxt("data/pred_fft.txt", pred_fft, fmt="%d")
    print(f"\nint16 all-FFT argmax vs int16 direct: {100*np.mean(pred_fft == pred_int):.1f}% of {N}")
    print("\nFFT H shards and shift headers:")
    OGO = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.fft_og}
    for p in convs:
        f_ = p["fft"]; IN, nf, nm = p["IN"], f_["NFFT"], p["name"]
        for old_ in glob.glob(f"data/{nm}_hfft_*-rtp.txt") + glob.glob(f"data/{nm}_hcas_*-rtp.txt"):
            os.remove(old_)                    # a stale file of the other layout would be loaded
        if a.fft_layout == "cascade":
            # One kernel per (input channel c, output group g): H[o in g][c][bin], NFFT*OG cint16
            if f_["NB"] != 1:
                sys.exit(f"{nm}: the cascade layout needs one block per channel (NB={f_['NB']}): use --nfft full")
            # Largest group whose weights fit 16 KB per kernel. Where its inverse transform would
            # take 4 blocks of 1,024 per firing, which the DSP Library gets wrong on the AI Engine
            # (designs/test/fft_windows), gen_fft_graph.py splits it in two transforms of 2.
            og = OGO.get(nm) or max(o for o in range(1, F + 1) if F % o == 0 and nf * o * 4 <= 16384)
            if F % og: sys.exit(f"{nm}: {F} output channels not divisible by groups of {og}")
            ng = F // og
            for c in range(IN):
                for g in range(ng):
                    blk = f_["Hq"][g*og:(g+1)*og, c, :]                      # (og, NFFT)
                    inter = np.empty(blk.size * 2, dtype=np.int64)
                    inter[0::2] = blk.real.astype(np.int64).flatten(); inter[1::2] = blk.imag.astype(np.int64).flatten()
                    np.savetxt(f"data/{nm}_hcas_{c}_{g}-rtp.txt", inter, fmt="%d")
            u = nm.upper()
            with open(f"data/{nm}_fft_shifts.h", "w") as fh:
                fh.write("// generated by gen_vectors.py -- do not edit\n#pragma once\n")
                for k_ in ("HS", "SF", "SM", "SI"):
                    fh.write(f"static constexpr int {k_}_{u} = {f_[k_]};\n")
                fh.write(f"static constexpr unsigned NFFT_{u} = {nf};\nstatic constexpr unsigned L_{u}    = {f_['L']};\n")
                fh.write(f"// cascade layout: {IN} input channels x {ng} chains of {og} output channels\n")
                fh.write(f"static constexpr unsigned OG_{u}   = {og};\nstatic constexpr unsigned G_{u}    = {ng};\n")
            print(f"  {nm:>4s}: NFFT {nf}, one block, {ng} chain(s) x {IN} kernels, {og} output channels each: "
                  f"{og*nf*4/1024:.1f} KB of H per kernel, inverse transform of {og} x {nf} per chain")
            continue
        # Two memories bound a shard: its slice of H (ops*IN*NFFT cint16) and its regroup
        # input (NB blocks * ops channels * NFFT cint16, single-buffered). For deep layers H
        # binds; for w1 (1024 samples, 18 blocks) the regroup buffer does -- which is why the
        # 32-filter w1 needed 8 shards although its whole H is only 16 KB.
        if nm in SHARDS: ns = SHARDS[nm]
        else:
            ns = next(s for s in range(1, F + 1) if F % s == 0
                      and (F // s) * IN * nf * 4 <= 16384
                      and f_["NB"] * (F // s) * nf * 4 <= 18432)
        if F % ns: sys.exit(f"{nm}: {F} not divisible by {ns} shards")
        ops = F // ns
        for s in range(ns):
            blk = f_["Hq"][s*ops:(s+1)*ops]
            inter = np.empty(blk.size * 2, dtype=np.int64)
            inter[0::2] = blk.real.astype(np.int64).flatten(); inter[1::2] = blk.imag.astype(np.int64).flatten()
            np.savetxt(f"data/{nm}_hfft_{s}-rtp.txt", inter, fmt="%d")
        u = nm.upper()
        with open(f"data/{nm}_fft_shifts.h", "w") as fh:
            fh.write("// generated by gen_vectors.py -- do not edit\n#pragma once\n")
            for k_ in ("HS", "SF", "SM", "SI"):
                fh.write(f"static constexpr int {k_}_{u} = {f_[k_]};\n")
            fh.write(f"static constexpr unsigned NFFT_{u} = {nf};\nstatic constexpr unsigned L_{u}    = {f_['L']};\n")
        print(f"  {nm:>4s}: NFFT {nf}, {ns} shards x {ops} output channels: "
              f"{ops*IN*nf*4/1024:.1f} KB of H, {f_['NB']*ops*nf*4/1024:.1f} KB regroup buffer each")
print("\nwrote data/, act_shifts_top.h, arch_top.h" + (", dense headers" if os.path.isdir(os.path.join(a.dense_src, 'dense_w16')) else ""))