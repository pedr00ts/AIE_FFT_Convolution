#!/usr/bin/env python3
"""
Pin every kernel to the core it had in an earlier, successful build.

    python3 pins_from_build.py <simulation build>/Work/reports/radioml_top_app_aie_mapped.aiecst \
            pins_f24_fft_sim.aiecst

Only the kernel-to-core assignments are kept. Use it when a graph that placed for simulation
(PLIO) fails global placement with GMIO ports: the kernels are the same.
"""
import json, sys

src, dst = sys.argv[1], sys.argv[2]
nc = json.load(open(src))["NodeConstraints"]
out = {}
for name, v in nc.items():
    t = v.get("tile", {})
    if t.get("tile_type") == "core" and "column" in t and "row" in t:
        out[name] = {"tile": {"tile_type": "core", "column": t["column"], "row": t["row"]}}
if not out:
    sys.exit(f"{src}: no kernel placements found")
json.dump({"NodeConstraints": out}, open(dst, "w"), indent=2)
cores = {(v["tile"]["column"], v["tile"]["row"]) for v in out.values()}
print(f"wrote {dst}: {len(out)} kernels on {len(cores)} cores")