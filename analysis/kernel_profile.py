#!/usr/bin/env python3
"""
Instruction time per inference of every kernel, with its layer and stage.

    python3 ../../../analysis/kernel_profile.py --cycles cycles.txt \
        --mapped Work/reports/radioml_top_app_aie_mapped.aiecst --inferences 16 \
        --design C4-24_fft-sync --out kprof.csv

--cycles is the output of read_cycles.py for the build, --mapped its kernel placement and
--inferences the inferences of the profiled run. One CSV row per core: kernels, layer,
stage, instruction time per inference (0.8 ns per instruction), cycles inside run() per
inference, and total cycles. Instruction time measures compute: stream-fed kernels stall
inside run().
"""
import argparse, collections, csv, json, re

NS = 0.8   # ns per AIE cycle at 1.25 GHz

ap = argparse.ArgumentParser()
ap.add_argument("--cycles", required=True)
ap.add_argument("--mapped", required=True)
ap.add_argument("--inferences", type=int, required=True)
ap.add_argument("--design", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()


def parse_cycles(path):
    txt = open(path).read()
    out = {}
    for blk in re.split(r"=+ aiesimulator_output/", txt)[1:]:
        m = re.match(r"profile_funct_(\d+)_(\d+)\.xml", blk)
        if not m:
            continue
        num = lambda pat: int(re.search(pat, blk).group(1).replace(",", "")) if re.search(pat, blk) else 0
        runs = [int(x.replace(",", "")) for x in re.findall(r"^\s+run\s+([\d,]+)", blk, re.M)]
        out[(int(m.group(1)), int(m.group(2)))] = dict(
            total=num(r"total cycles\s+([\d,]+)"), instr=num(r"instructions\s+([\d,]+)"),
            run=max(runs) if runs else 0)      # largest run line = the core's aggregate
    return out


def classify(name):
    n = name.replace("aie_dut.", "").replace("dut.", "")
    m = re.search(r"w(\d+)", n)
    layer = f"w{m.group(1)}" if m else "?"
    rules = [(r"^front", "frontend"), (r"^fwd", "fwd_fft"), (r"^(s2s|scat)", "scatter"),
             (r"^mac", "pointwise"), (r"^inv", "inv_fft"), (r"^sav", "save"),
             (r"^(cat|root)", "concat"), (r"^fr_", "framer"),
             (r"layer_w\d+_fft\.front", "frontend"), (r"layer_w\d+_fft\.fwd", "fwd_fft"),
             (r"layer_w\d+_fft\.s2s", "scatter"), (r"layer_w\d+_fft\.mac", "pointwise"),
             (r"layer_w\d+_fft\.inv", "inv_fft"), (r"layer_w\d+_fft\.sav", "save"),
             (r"layer_w\d+_fft\.cat", "concat")]
    for pat, st in rules:
        if re.search(pat, n):
            return layer, st
    if n.startswith("layer_w") and m:
        k = int(m.group(1))
        if k >= 16:
            return layer, "dense"
        return layer, ("pool" if k % 2 == 0 else "conv")
    return layer, "other"


prof = parse_cycles(a.cycles)
nodes = json.load(open(a.mapped))["NodeConstraints"]
oncore = collections.defaultdict(list)
for k, v in nodes.items():
    t = v.get("tile", {})
    if t.get("tile_type") == "core":
        oncore[(t["column"], t["row"])].append(k)

rows, missing = [], []
for core, names in sorted(oncore.items()):
    p = prof.get(core)
    if p is None:
        missing.append(core); continue
    cls = sorted({classify(n) for n in names})
    rows.append(dict(design=a.design, core=f"{core[0]}_{core[1]}",
                     kernels=" ".join(n.replace("aie_dut.dut.", "").replace("aie_dut.", "") for n in names),
                     layer="+".join(sorted({c[0] for c in cls})), stage="+".join(sorted({c[1] for c in cls})),
                     instr_us=round(p["instr"] * NS / 1000 / a.inferences, 2),
                     run_us=round(p["run"] * NS / 1000 / a.inferences, 2),
                     run_cycles_per_inf=round(p["run"] / a.inferences),
                     total_cycles=p["total"]))
extra = sorted(set(prof) - set(oncore))

with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

tot = sum(r["instr_us"] for r in rows)
span = max(p["total"] for p in prof.values()) * NS / 1000
print(f"{a.design or a.cycles}: {len(rows)} profiled cores, {sum(len(v) for v in oncore.values())} kernels; "
      f"instruction time {tot:,.1f} us per inference (sim span {span:,.0f} us)")
if missing:
    print(f"  WARNING {len(missing)} mapped cores have no profile (wrong --cycles/--mapped pair?): {missing[:6]}")
if extra:
    print(f"  WARNING {len(extra)} profiled cores are not in the mapping: {extra[:6]}")
for key in ("stage", "layer"):
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        g = agg[r[key]]; g[0] += 1; g[1] += r["instr_us"]; g[2] = max(g[2], r["instr_us"])
    print(f"  by {key}: " + "; ".join(f"{k} {g[0]} cores {g[1]:.1f} us (max {g[2]:.1f})"
                                      for k, g in sorted(agg.items(), key=lambda x: -x[1][1])))
top = sorted(rows, key=lambda r: -r["instr_us"])[:5]
print("  slowest: " + "; ".join(f"{r['kernels'].split()[0]} {r['instr_us']}" for r in top))
print(f"wrote {a.out}")