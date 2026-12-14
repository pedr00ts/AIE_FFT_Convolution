#!/usr/bin/env python3
"""
Copy a placement (.aiecst) with some layers left for the compiler to place.

    python3 free_layer_placement.py placement.aiecst placement_free.aiecst --free w3
    python3 free_layer_placement.py placement.aiecst placement_tiles.aiecst --free w3 --tiles-only
    python3 free_layer_placement.py Work/temp/radioml_top_app_aie_mapped.aiecst placement_board.aiecst --drop-io

When the graph of a layer changes, its old buffer offsets collide with the new buffers
(AIE-PRE-MAPPER-49). --free drops every constraint naming those layers. --tiles-only keeps
only the kernel tiles and the I/O locations. --drop-io drops the PLIO and GMIO locations, to
seed a board build with the placement of a simulation build, or the other way round.
"""
import argparse, json, re

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--free", nargs="*", default=[], help="layer names to leave free, e.g. w3")
ap.add_argument("--tiles-only", action="store_true", help="keep only kernel tiles and shim locations")
ap.add_argument("--drop-io", action="store_true", help="drop the plio_*/gmio_* port locations (simulation <-> board)")
a = ap.parse_args()

d = json.load(open(a.src))
pat = re.compile(r"_(%s)(?=[\[._]|$)" % "|".join(map(re.escape, a.free))) if a.free else None
freed = lambda name: bool(pat and pat.search(name))

out, n = {}, dict(kept=0, freed=0, trimmed=0, ports_kept=0, ports_dropped=0, io=0)
nodes = {}
for name, c in d.get("NodeConstraints", {}).items():
    if freed(name):
        n["freed"] += 1; continue
    if a.drop_io and "tile" not in c and re.match(r"(aie_dut\.)?(plio|gmio)_", name):
        n["io"] += 1; continue
    if a.tiles_only:
        c2 = {k: v for k, v in c.items() if k in ("tile", "shim")}
        if not c2:
            n["trimmed"] += 1; continue
        if c2 != c: n["trimmed"] += 1
        c = c2
    nodes[name] = c; n["kept"] += 1
out["NodeConstraints"] = nodes

if not a.tiles_only and "PortConstraints" in d:
    ports = {}
    for name, c in d["PortConstraints"].items():
        if freed(name): n["ports_dropped"] += 1; continue
        ports[name] = c; n["ports_kept"] += 1
    out["PortConstraints"] = ports
else:
    n["ports_dropped"] = len(d.get("PortConstraints", {}))

for k, v in d.items():                       # anything else in the file is carried over as it is
    if k not in ("NodeConstraints", "PortConstraints") and not a.tiles_only:
        out[k] = v
json.dump(out, open(a.dst, "w"), indent=2)
print(f"{a.dst}: nodes kept {n['kept']}, freed {n['freed']}"
      + (f", reduced to tile/shim {n['trimmed']}" if a.tiles_only else "")
      + f"; buffer ports kept {n['ports_kept']}, dropped {n['ports_dropped']}"
      + (f"; I/O port locations dropped {n['io']}" if a.drop_io else "")
      + (f"  (free: {' '.join(a.free)})" if a.free else ""))
if a.drop_io and n["io"] == 0:
    print("note: no plio_*/gmio_* location in the file")
if a.free and n["freed"] == 0 and n["ports_dropped"] == 0:
    # A file whose layers were freed before has nothing left to free
    print(f"note: no constraint names a layer in {a.free}: already free, or check the layer names")
