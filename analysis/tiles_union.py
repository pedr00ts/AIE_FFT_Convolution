#!/usr/bin/env python3
"""tiles_union.py -- kernels, compute tiles, buffer tiles and tiles in use from Map_Report.csv files.

    python3 tiles_union.py [--why] <tree>/Map_Report.csv [more maps ...]

--why also lists, for buffers on tiles with no kernel, which kernel each comes from

compute tiles = tiles holding at least one kernel (CLUSTER section)
tiles in use  = union of compute tiles and tiles holding a buffer (BUFFER section, MEMORY_GROUP)
buffer-only   = buffer tiles with no kernel
"""
import csv, re, sys

def tile(s):
    m = re.match(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", s.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None

flags = [a for a in sys.argv[1:] if a.startswith("--")]
for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
    sec, kern, ctiles, btiles, bufs = None, 0, set(), set(), []
    for r in csv.reader(open(f)):
        if not r:
            continue
        if r[0] in ("BUFFER", "PLIO", "CLUSTER"):
            sec = r[0]; continue
        if sec == "BUFFER" and len(r) > 4 and (t := tile(r[4])):
            btiles.add(t)
            bufs.append((t, r[1] if r[1] != "-" else r[2], int(r[3]) if r[3].isdigit() else 0))
        elif sec == "CLUSTER" and len(r) > 2 and (t := tile(r[2])):
            kern += len([k for k in r[1].split(",") if k.strip()])
            ctiles.add(t)
    print(f"{f}\n   kernels {kern}   compute tiles {len(ctiles)}   buffer tiles {len(btiles)}   "
          f"buffer-only {len(btiles - ctiles)}   tiles in use {len(ctiles | btiles)}")
    if "--why" in flags:
        only = btiles - ctiles
        tot = sum(b for _, _, b in bufs); off = sum(b for t, _, b in bufs if t in only)
        print(f"   buffer memory {tot/1024:.1f} KiB in all, {off/1024:.1f} KiB ({100*off/max(tot,1):.0f}%) on buffer-only tiles")
        by = {}
        for t, inst, size in bufs:
            if t in only:
                m = re.search(r"\.dut\.(\w+?)(?:\[|\.|$)", inst)
                k = (m.group(1) + (" scratch" if "tmp" in inst else "")) if m else "unnamed (RTP, table or lock)"
                d = by.setdefault(k, [set(), 0, 0]); d[0].add(t); d[1] += 1; d[2] += size
        print("   buffers on buffer-only tiles, by source kernel:")
        for k, (ts, n, b) in sorted(by.items(), key=lambda x: -x[1][2]):
            print(f"      {k:24s} {n:4d} buffers  {b/1024:8.1f} KiB  on {len(ts):3d} tiles")