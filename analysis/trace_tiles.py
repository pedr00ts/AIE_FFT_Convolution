#!/usr/bin/env python3
r"""
trace_tiles.py -- the --tiles list for vcd_tiles.py gantt, from a build's own placement.

    python3 trace_tiles.py Work/temp/radioml_top_app_aie_mapped.aiecst trace_lat_present.txt > tiles.txt

trace_lat_present.txt is the output of
    vcd_tiles.py list trace_lat.vcd --match 'cm\.event_trace\.event28_active$'
and says which tiles the trace has. The placement counts core rows from 0 while the simulator
names array rows from 1 (row 0 is the shim): the offset that matches the most kernels is used,
and reported on stderr.

One entry per kernel, col_row=label, ordered layer by layer and in dataflow order inside a
layer: frontend (fr_/front_), forward FFT, convolution or pointwise kernels, inverse FFT, save,
concat; pools and dense layers are layers of their own. Labels drop the aie_dut.dut. prefix and
the .kk / .FFTwinproc.m_fftKernels[0] suffixes.
"""
import json, re, sys

nc = json.load(open(sys.argv[1]))["NodeConstraints"]
present = set(re.findall(r"tile_(\d+_\d+)\.cm\.event_trace", open(sys.argv[2]).read()))

kern = {}
for name, v in nc.items():
    if "tile" not in v:
        continue
    lab = name.replace("aie_dut.dut.", "").replace(".FFTwinproc.m_fftKernels[0]", "")
    lab = re.sub(r"\.kk$", "", lab)
    lab = re.sub(r"[ ,=]", "_", lab)
    kern[lab] = (v["tile"]["column"], v["tile"]["row"])

best = max((0, 1), key=lambda off: sum(f"{c}_{r + off}" in present for c, r in kern.values()))
hit = sum(f"{c}_{r + best}" in present for c, r in kern.values())
print(f"{len(kern)} kernels, {hit} found in the trace with row offset +{best}", file=sys.stderr)
if hit == 0:
    sys.exit("no kernel tile is in the trace: check trace_lat_present.txt")

STAGE = {"fr": 0, "front": 0, "fwd": 1, "pw": 2, "inv": 3, "sav": 4, "cat": 5}
def key(lab):
    m = re.match(r"([a-z]+)_w(\d+)", lab)
    pre, layer = (m.group(1), int(m.group(2))) if m else (lab, 99)
    st = STAGE.get(pre, 2)                          # layer_wN: convolution, pool or dense
    idx = [int(x) for x in re.findall(r"\d+", lab[m.end():] if m else "")]
    return (layer, st, idx)

order = sorted(kern, key=key)
print(",".join(f"{kern[l][0]}_{kern[l][1] + best}={l}" for l in order))
