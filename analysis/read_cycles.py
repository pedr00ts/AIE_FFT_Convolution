#!/usr/bin/env python3
"""
read_cycles.py -- per-function cycle counts from aiesimulator --profile output.

Schema (Vitis 2024.2 profile_funct_<n>_<m>.xml):
    <profile>
      <total_cycle_count>        core cycles, whole run
      <total_instruction_count>  instructions retired
      <function>
        <function_name>                       top-level entry (_main_init)
        <function_time><total_cycle_count>    self
        <function_and_descendants_time><total_cycle_count>  cumulative
        <callee>
          <mangled_function_name>
          <function_time><cycle_count>                       self
          <function_and_descendants_time><cycle_count>       cumulative
"""
import glob, sys, xml.etree.ElementTree as ET

def txt(node, *path):
    for p in path:
        if node is None: return None
        node = node.find(p)
    return node.text.strip() if node is not None and node.text else None

files = sorted(glob.glob("aiesimulator_output/profile_funct_*.xml"))
if not files:
    sys.exit("no aiesimulator_output/profile_funct_*.xml -- run 'make profile' first")

grand = 0
for f in files:
    root = ET.parse(f).getroot()
    cyc  = int(txt(root, "total_cycle_count") or 0)
    ins  = int(txt(root, "total_instruction_count") or 0)
    core = (txt(root, "processor") or "?").split(".")[-3:]
    grand += cyc
    print(f"\n=== {f}   core {'.'.join(core)}")
    print(f"    total cycles       {cyc:>12,d}")
    print(f"    instructions       {ins:>12,d}")
    if cyc: print(f"    IPC                {ins/cyc:>12.3f}   "
                  f"({'compute-bound, not stalling' if ins/cyc > 0.8 else 'STALLING'})")

    rows = []
    for fn in root.iter("function"):
        n = txt(fn, "function_name") or txt(fn, "mangled_function_name")
        s = txt(fn, "function_time", "total_cycle_count") or txt(fn, "function_time", "cycle_count")
        c = (txt(fn, "function_and_descendants_time", "total_cycle_count")
             or txt(fn, "function_and_descendants_time", "cycle_count"))
        if n: rows.append((n, int(s or 0), int(c or 0)))
    for ce in root.iter("callee"):
        n = txt(ce, "function_name") or txt(ce, "mangled_function_name")
        s = txt(ce, "function_time", "cycle_count") or txt(ce, "function_time", "total_cycle_count")
        c = (txt(ce, "function_and_descendants_time", "cycle_count")
             or txt(ce, "function_and_descendants_time", "total_cycle_count"))
        if n: rows.append((n, int(s or 0), int(c or 0)))

    print(f"\n    {'function':<52s} {'self':>12s} {'cumulative':>12s}")
    for n, s, c in sorted(rows, key=lambda r: -r[1])[:15]:
        print(f"    {n[:52]:<52s} {s:>12,d} {c:>12,d}")

print(f"\nTOTAL across {len(files)} core(s): {grand:,d} cycles = {grand*0.8/1000:.1f} us @1.25 GHz")