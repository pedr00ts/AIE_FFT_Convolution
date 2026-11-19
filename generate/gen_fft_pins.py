#!/usr/bin/env python3
"""
gen_fft_pins.py -- structured placement for an all-FFT graph written by gen_fft_graph.py, in
the pattern of the C4-24 FFT designs' pins_fft_structured.aiecst:

  * layers left to right, starting at --start-col;
  * spread out, as a packed placement failed global placement at 204 kernels: per layer,
    frontend columns first (frontend above its forward FFT, pairs at rows 7/6 and 3/2, the
    spectrum merge next to a forward FFT); then the shards, each pointwise (row r), inverse FFT (r+1) and
    regroup (r+2) stacked in one column, two per column at r = 0 and r = 4, so rows 3 and 7
    stay free for buffers; then free columns for the output concat(s) and pool;
  * pool-only stages, then the dense head, in two tail columns.
  * Concats, roots, pools and the dense head are NOT pinned unless --pin-concat: every concat
    input arrives by DMA, and the placer needs freedom to find enough free receive channels.

Only kernels are pinned; buffers and I/O are left to the compiler.

    python3 gen_fft_pins.py radioml_top_graph.h pins_k31_fft.aiecst [--start-col 5]
"""
import argparse, json, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("graph")
ap.add_argument("out")
ap.add_argument("--start-col", type=int, default=5)
ap.add_argument("--ncols", type=int, default=50, help="AIE array columns (VC1902: 50)")
ap.add_argument("--pin-concat", action="store_true",
                help="also pin the concats, roots, pools and dense head (default: leave them to the "
                     "placer, which must fit up to 8 incoming DMA buffers around each concat)")
a = ap.parse_args()

src = open(a.graph).read()
body = src[src.index("class radioml_top_graph"):src.index("radioml_top_graph( void )")]

# member declarations: "<type> name[N];" or "<type> a, b;"
decl = {}            # name -> count (None = scalar)
order = []
for ln in body.splitlines():
    ln = ln.split("//")[0].strip()
    if not ln.endswith(";") or ln.startswith(("port<", "public", "class")):
        continue
    names = ln[:-1].split(">")[-1] if ">" in ln else ln[:-1].split(None, 1)[1]
    for nm in names.split(","):
        nm = nm.strip()
        m = re.fullmatch(r"(\w+)(?:\[(\d+)\])?", nm)
        if not m:
            continue
        decl[m.group(1)] = int(m.group(2)) if m.group(2) else None
        order.append(m.group(1))

P = "aie_dut.dut."
pins = {}
free = []             # (name, col, row) for kernels pinned only with --pin-concat
def pin(name, col, row):
    if not (0 <= col < a.ncols and 0 <= row < 8):
        sys.exit(f"{name}: tile ({col},{row}) outside the array")
    if (col, row) in pins.values():
        sys.exit(f"{name}: tile ({col},{row}) already used")
    pins[name] = (col, row)

FFT = ".FFTwinproc.m_fftKernels[0]"
layers = [m for m in order if re.fullmatch(r"mac_w\d+", m)]
col = a.start_col
for mac in layers:
    nm = mac[4:]                       # w1, w3, ...
    S = decl[mac]
    nc = -(-S // 2)
    # frontend columns first: frontend above its forward FFT, two pairs per column
    # (rows 7/6 and 3/2); the spectrum merge or spectrum_stream at row 0 of the last one
    if f"front_{nm}" in decl:          # w1 structure: plain kernel + one forward FFT
        fr = [(f"{P}front_{nm}", f"{P}fwd_{nm}{FFT}")]
    else:
        fronts = sorted((m for m in decl if re.fullmatch(rf"front_{nm}_\d+", m)),
                        key=lambda x: int(x.rsplit("_", 1)[1]))
        fr = [(f"{P}{f}.kk",
               f"{P}fwd_{nm}[{i}]{FFT}" if decl.get(f"fwd_{nm}") else f"{P}fwd_{nm}{FFT}")
              for i, f in enumerate(fronts)]
    nfc = -(-len(fr) // 2)
    for i, (fk, wk) in enumerate(fr):
        c, top = col + i // 2, (7 if i % 2 == 0 else 3)
        pin(fk, c, top); pin(wk, c, top - 1)
    merge = f"scat_{nm}" if f"scat_{nm}" in decl else (f"s2s_{nm}" if f"s2s_{nm}" in decl else None)
    if merge:
        # next to a forward FFT: under the single pair (row 5), or under the 3/2 pair (row 1)
        pin(f"{P}{merge}" + (".kk" if merge.startswith("scat") else ""), col + nfc - 1,
            5 if len(fr) == 1 else 1)
    col += nfc
    # shards: pointwise / inverse FFT / regroup stacked, two per column at rows 0-2 and
    # 4-6, leaving rows 3 and 7 free in every shard column for buffers
    for s in range(S):
        c, r = col + s % nc, (0 if s < nc else 4)
        pin(f"{P}mac_{nm}[{s}].kk", c, r)
        pin(f"{P}inv_{nm}[{s}]{FFT}", c, r + 1)
        pin(f"{P}sav_{nm}[{s}].kk", c, r + 2)
    col += nc
    # output concat(s) and pool: by default NOT pinned (see --pin-concat); one or two columns
    # are left free after the shards so the placer can put them, with the DMA buffers they
    # need, next to the layer
    pool = f"{P}layer_w{int(nm[1:]) + 1}_0.kk"
    if f"cat_{nm}" in decl:
        free.append((f"{P}cat_{nm}.kk", col, 5)); free.append((pool, col, 2))
        col += 1
    else:
        G = decl[f"grp_{nm}"]
        # groups at rows 0, 3, 6 of a column share no memory module vertically
        for g in range(G):
            free.append((f"{P}grp_{nm}[{g}].kk", col + 2 * (g // 3), [0, 3, 6][g % 3]))
        gc = 2 * ((G - 1) // 3) + 1
        free.append((f"{P}root_{nm}.kk", col + gc, 4)); free.append((pool, col + gc, 1))
        col += gc + 1

# pool-only stages and dense head, every other row
tail = [m for m in order if re.fullmatch(r"layer_w\d+_0", m)
        and f"{P}{m}.kk" not in pins and all(f"{P}{m}.kk" != f[0] for f in free)]
pools = [m for m in tail if int(m[7:-2]) < 16]
dense = [m for m in tail if int(m[7:-2]) >= 16]
for i, m in enumerate(pools):
    free.append((f"{P}{m}.kk", col, [6, 4, 2, 0, 7, 5, 3, 1][i]))
for i, m in enumerate(dense):
    free.append((f"{P}{m}.kk", col + 1, [0, 2, 4, 6][i]))
last = col + 1
if a.pin_concat:
    for name, c, r in free:
        pin(name, c, r)

nk = len(pins)
json.dump({"NodeConstraints": {k: {"tile": {"tile_type": "core", "column": c, "row": r}}
                               for k, (c, r) in pins.items()}},
          open(a.out, "w"), indent=2)
print(f"{nk} kernels pinned ({len(free)} concat/pool/dense left to the placer{', now pinned too' if a.pin_concat else ''}), columns {a.start_col}..{last} -> {a.out}")