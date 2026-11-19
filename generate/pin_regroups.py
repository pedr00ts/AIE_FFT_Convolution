#!/usr/bin/env python3
"""pin_regroups.py -- keep every FFT regroup input block off the last 512 bytes of a tile.

    python3 pin_regroups.py Map_Report.csv radioml_top_app.cpp [--dry-run]

Every build in which a regroup (sav_w*) input block ended at byte 32,768 of a tile's data memory
deadlocked (6 simulations, 1 board run); every build without one ran. Moving one block lets the
compiler put another one there, so this pins ALL regroup input blocks: blocks already safe keep
the address the map gives them, blocks in the last 512 bytes move to a free, 32-byte aligned gap
of the same memory module that also stays clear of the last 512 bytes. Each regroup port gets one
location<buffer> line in the app's dut_graph constructor, replacing any written before.
Recompile and check the new Map_Report.csv: no regroup block may end at byte 32,768.
"""
import csv, re, sys
from collections import defaultdict

MEM, TAIL, ALIGN = 32768, 512, 32
args = [a for a in sys.argv[1:] if not a.startswith("--")]
dry = "--dry-run" in sys.argv
mapf, appf = args[0], args[1]

used = defaultdict(list)      # tile -> [(start, end, name)]
ports = defaultdict(list)     # "sav_w3[2]" -> [(tile, start, size, name)]
for r in csv.reader(open(mapf)):
    if len(r) < 7 or not r[5].strip().isdigit():
        continue
    tile = tuple(int(x) for x in re.findall(r"\d+", r[4]))
    start, size = int(r[5]) * 8192 + int(r[6]), int(r[3])
    used[tile].append((start, start + size, r[0]))
    m = re.search(r"(sav_w\d+\[\d+\])\.kk\.pi0", r[2] or "")
    if m:
        ports[m.group(1)].append((tile, start, size, r[0]))

def free_gap(tile, size, avoid_bank=None):
    occ = sorted(used[tile])
    limit = MEM - TAIL
    for prefer in (True, False):
        a = 0
        while a + size <= limit:
            if prefer and avoid_bank is not None and a // 8192 == avoid_bank:
                a += ALIGN; continue
            if (a // 8192) != ((a + size - 1) // 8192):          # do not straddle banks
                a = ((a // 8192) + 1) * 8192; continue
            clash = [e for (s, e, _) in occ if s < a + size and a < e]
            if not clash:
                return a
            a = (max(clash) + ALIGN - 1) // ALIGN * ALIGN
    return None

lines, moves = [], []
for name in sorted(ports, key=lambda n: (int(re.search(r"w(\d+)", n).group(1)), int(re.search(r"\[(\d+)\]", n).group(1)))):
    bufs = ports[name]
    if len(bufs) not in (1, 2):
        sys.exit(f"{name}: expected 1 or 2 input buffers, map has {len(bufs)}")
    addrs = []
    for i, (tile, start, size, bname) in enumerate(bufs):
        if start + size == MEM:
            other_bank = bufs[1 - i][1] // 8192 if len(bufs) == 2 and bufs[1 - i][0] == tile else None
            a = free_gap(tile, size, other_bank)
            if a is None:
                sys.exit(f"{name}: no free {size}-byte gap in {tile} outside the last {TAIL} bytes")
            used[tile].append((a, a + size, bname + "*"))
            moves.append(f"{name}: {bname} moved in {tile} from 0x{start:04X} to 0x{a:04X}")
            start = a
        addrs.append(f"address({tile[0]}, {tile[1]}, 0x{start:04X})")
    rhs = f"{{ {', '.join(addrs)} }}" if len(addrs) == 2 else addrs[0]
    lines.append(f"    location<buffer>(dut.{name}.kk.in[0]) = {rhs};  // pin_regroups.py")

print("\n".join(moves) if moves else "no regroup block at the end of a tile")
print(f"{len(lines)} regroup ports pinned")
if dry:
    print("\n".join(lines)); sys.exit(0)
s = open(appf).read()
s = "".join(l for l in s.splitlines(True)
            if "pin_regroups.py" not in l and "keep the regroup block off" not in l)
anchor = "    connect<>(dut.data_o, gmio_out_data_o.in[0]);\n#endif\n"
if s.count(anchor) != 1:
    sys.exit("anchor line not found once in the app: is this a gen_fft_graph.py app?")
open(appf + ".bak", "w").write(open(appf).read())
open(appf, "w").write(s.replace(anchor, anchor + "\n".join(lines) + "\n"))
print(f"wrote {appf} (backup {appf}.bak)")