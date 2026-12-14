#!/usr/bin/env python3
"""
Write the --tiles list for vcd_tiles.py gantt from the placement of a build.

    python3 trace_tiles.py Work/temp/radioml_top_app_aie_mapped.aiecst trace_lat_present.txt > tiles.txt

trace_lat_present.txt lists the tiles in the trace (vcd_tiles.py list). The placement counts
core rows from 0 and the simulator from 1; the offset that matches the most kernels is used.
One entry per kernel, col_row=label, in dataflow order within each layer.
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
