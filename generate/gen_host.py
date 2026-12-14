#!/usr/bin/env python3
"""
Write the XRT host programs of a design.

Run it in the design folder after `make hw`:

    python3 ../../../generate/gen_host.py --mode latency --run-first --out host/latency_pipeline.cpp
    python3 ../../../generate/gen_host.py --mode tput --input data/data_iq_board.txt --out host/tput.cpp

It reads the RTP loads of radioml_top_app.cpp, the sizes of data/*-rtp.txt and the port
names in Work/ps/c_rts/aie_control_xrt.cpp, so a wrong port name fails here, not on the board.

Modes:
  latency  one inference per process: AIE latency from GMIO input to GMIO output, and wall
           clock. Run it 21 times and drop the first (cold start).
  tput     N inferences from --input: interval over N-1 inferences, wall clock, and
           board_out.txt (24 values per line) for board_eval.py score.

Host arrays are static and 32-byte aligned: stack arrays crash with SIGBUS on the board.
"""
import argparse, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("latency", "tput"), required=True)
ap.add_argument("--app", default="radioml_top_app.cpp")
ap.add_argument("--control", default="Work/ps/c_rts/aie_control_xrt.cpp")
ap.add_argument("--input", default=None, help="tput: input file (default data/data_iq_board.txt); "
                "latency: default data/data_iq.txt (first frame used)")
ap.add_argument("--out", required=True)
ap.add_argument("--from-control", action="store_true",
                help="framework apps: take the RTP ports from the compiled control code and map them to data files by name")
ap.add_argument("--run-first", action="store_true",
                help="latency: start the graph before the input DMA, so the counter excludes graph start-up")
ap.add_argument("--settle-us", type=int, default=0,
                help="run-first: wait this long after run() returns before sending the input")
ap.add_argument("--warm", action="store_true",
                help="latency: 1 warm-up + 20 measured runs inside one process")
a = ap.parse_args()

SAMPLES_I, SAMPLES_O = 2048, 24
app = open(a.app).read()
if re.search(r"^\s*#define\s+USE_PLIO", app, re.M):
    sys.exit(f"{a.app} still has '#define USE_PLIO': this is the simulation app, not the GMIO build")


def count_ints(path):
    if not os.path.exists(path):
        sys.exit(f"missing {path}")
    n = 0
    with open(path) as f:
        for ln in f:
            n += len(ln.split())
    return n


# RTP ports and their files, from the load blocks of the app
main = app[app.find("int main"):]
var2file, rtps = {}, []           # rtps: (port, file, slice); slice = (start, count) or None
for ln in main.splitlines():
    m = re.search(r'read_file<[^>]*>\(\s*"([^"]+)"\s*,\s*(\w+)\s*\)', ln)
    if m:
        var2file[m.group(2)] = m.group(1)
    for m in re.finditer(r"aie_dut\.update\(\s*aie_dut\.([\w.]+)\s*,\s*(\w+)\s*,", ln):
        port, var = m.group(1), m.group(2)
        if var not in var2file:
            sys.exit(f"cannot tell which file feeds {port} (variable {var})")
        rtps.append((port, var2file[var], None))

# FFT shard arrays: hfft_<L>[S], biases_<L>[S]
for m in re.finditer(r"port<direction::in>\s*hfft_(\w+)\[(\d+)\]\s*,\s*biases_\1\[(\d+)\]", app):
    nm, S = m.group(1), int(m.group(2))
    ball = f"data/{nm}_biases-rtp.txt"
    F = count_ints(ball)
    if F % S:
        sys.exit(f"{ball}: {F} biases not divisible by {S} shards")
    ops = F // S
    for s in range(S):
        rtps.append((f"hfft_{nm}[{s}]", f"data/{nm}_hfft_{s}-rtp.txt", None))
        rtps.append((f"biases_{nm}[{s}]", ball, (s * ops, ops)))

# Full-length FFT chain arrays: hcas_<L>[c*G + g] from data/<L>_hcas_<c>_<g>-rtp.txt
# (input channel c, chain g), and the biases of save kernel t from a slice of
# <L>_biases-rtp.txt
for m in re.finditer(r"port<direction::in>\s*hcas_(\w+)\[(\d+)\]\s*,\s*biases_\1\[(\d+)\]", app):
    nm, NH, NS = m.group(1), int(m.group(2)), int(m.group(3))
    cg = []
    for f in os.listdir("data"):
        mm = re.fullmatch(rf"{nm}_hcas_(\d+)_(\d+)-rtp\.txt", f)
        if mm:
            cg.append((int(mm.group(1)), int(mm.group(2))))
    if not cg:
        sys.exit(f"hcas_{nm}[{NH}] declared but no data/{nm}_hcas_*_*-rtp.txt files (run make gen)")
    IN, G = max(c for c, _ in cg) + 1, max(g for _, g in cg) + 1
    if IN * G != NH or len(cg) != NH:
        sys.exit(f"hcas_{nm}: {NH} ports but {len(cg)} files for {IN} input channels x {G} chains")
    for c in range(IN):
        for g in range(G):
            rtps.append((f"hcas_{nm}[{c * G + g}]", f"data/{nm}_hcas_{c}_{g}-rtp.txt", None))
    ball = f"data/{nm}_biases-rtp.txt"
    F = count_ints(ball)
    if F % NS:
        sys.exit(f"{ball}: {F} biases not divisible by {NS} save kernels")
    ogs = F // NS
    for t in range(NS):
        rtps.append((f"biases_{nm}[{t}]", ball, (t * ogs, ogs)))

# Fallback for framework apps: RTP ports from the compiled control code, files by name
def rtps_from_control(names):
    out = []
    for nm in sorted(names):
        m = re.match(r"aie_dut\.(?:\w+\.)*layer_(w\d+)_(\d+)\.(weights|biases)(?:_(\d+))?$", nm)
        if not m:
            continue
        L, i, kind, bank = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        if L in ("w16", "w17", "w18"):
            f = f"data/{L}_{bank}_weights-rtp.txt" if (kind == "weights" and bank is not None) else f"data/{L}_{kind}-rtp.txt"
        else:
            f = f"data/{L}_{kind}_{i}-rtp.txt"
        out.append((nm[len("aie_dut."):], f, None))
    return out

if not rtps:
    if a.from_control:
        if not os.path.exists(a.control):
            sys.exit(f"--from-control needs {a.control}")
        allnames = set(re.findall(r'"(aie_dut\.[^"]+)"', open(a.control).read()))
        rtps = rtps_from_control(allnames)
        mapped = {"aie_dut." + p for p, _, _ in rtps}
        unmapped = sorted(n for n in allnames if re.search(r"(weights|biases)", n) and n not in mapped)
        if unmapped:
            sys.exit(f"RTP ports with no file rule (fix the convention before using this host): {unmapped[:10]}")
        print(f"RTP list taken from {a.control} ({len(rtps)} ports), files by naming convention")
    if not rtps:
        sys.exit("no RTP updates found in the app (framework app? rerun with --from-control)")

# Check every port name against the compiled control code
known = set()
if os.path.exists(a.control):
    known = set(re.findall(r'"(aie_dut\.[^"]+)"', open(a.control).read()))
else:
    print(f"WARNING: {a.control} not found: port names not checked (compile first)")


def xrt_name(port):
    cands = [f"aie_dut.{port}"]
    m = re.match(r"(\w+)\[(\d+)\]$", port)
    if m:
        cands += [f"aie_dut.{m.group(1)}_{m.group(2)}", f"aie_dut.{m.group(1)}.{m.group(2)}"]
    if not known:
        return cands[0]
    for c in cands:
        if c in known:
            return c
    sys.exit(f"port {port}: none of {cands} is in {a.control}.\n"
             f"Names it has (first 20): {sorted(known)[:20]}")


for io in ("aie_dut.gmio_in_data_iq", "aie_dut.gmio_out_data_o"):
    if known and io not in known:
        sys.exit(f"{io} not in {a.control}: was this compiled with GMIO (USE_PLIO removed)?")

# Write the program
decl, load, upd = [], [], []
files_cache = {}
for i, (port, path, sl) in enumerate(rtps):
    name = xrt_name(port)
    if sl is None:
        n = count_ints(path)
        decl.append(f"  alignas(32) static int16_t r{i}[{n}];   // {port} <- {path}")
        load.append(f'  read_file<int16_t,{n}>("{path}", r{i});')
    else:
        start, cnt = sl
        if path not in files_cache:
            nall = count_ints(path)
            k = len(files_cache)
            files_cache[path] = f"all{k}"
            decl.append(f"  alignas(32) static int16_t all{k}[{nall}];   // {path}")
            load.append(f'  read_file<int16_t,{nall}>("{path}", all{k});')
        decl.append(f"  alignas(32) static int16_t r{i}[{cnt}];   // {port} <- {path}[{start}:{start+cnt}]")
        load.append(f"  for (unsigned k = 0; k < {cnt}; k++) r{i}[k] = {files_cache[path]}[{start} + k];")
    upd.append(f'  my_graph.update("{name}", r{i});')

inp = a.input or ("data/data_iq_board.txt" if a.mode == "tput" else "data/data_iq.txt")
if a.mode == "tput":
    nv = count_ints(inp)
    if nv % SAMPLES_I:
        sys.exit(f"{inp}: {nv} values is not a whole number of frames")
    NITER = nv // SAMPLES_I
else:
    NITER = 1

head = f"""// Generated by gen_host.py --mode {a.mode} from {os.path.basename(a.app)}
// {len(rtps)} RTP updates; names checked against {a.control if known else '(unchecked)'}.
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_aie.h>
#include <xrt/xrt_graph.h>
#include <adf.h>
#include "read_file.h"

static constexpr int32_t  NUM_ITER      = {NITER};
static constexpr unsigned NUM_SAMPLES_I = {SAMPLES_I};
static constexpr unsigned NUM_SAMPLES_O = {SAMPLES_O};
static constexpr unsigned SIG_I_BYTES   = NUM_SAMPLES_I * 2 * NUM_ITER;
static constexpr unsigned SIG_O_BYTES   = NUM_SAMPLES_O * 2 * NUM_ITER;
static constexpr double   AIE_CLK_NS    = 0.8;

int main(int argc, char* argv[])
{{
  if (argc != 2) {{ std::cout << "USAGE: " << argv[0] << " <xclbin>" << std::endl; return 1; }}
  auto my_device   = xrt::device(0);
  auto xclbin_uuid = my_device.load_xclbin(argv[1]);
  auto sig_iq = xrt::aie::bo(my_device, SIG_I_BYTES, xrt::bo::flags::normal, 1);
  auto sig_o  = xrt::aie::bo(my_device, SIG_O_BYTES, xrt::bo::flags::normal, 1);
  int16_t* data_iq = sig_iq.map<int16_t*>();
  int16_t* data_o  = sig_o.map<int16_t*>();

{chr(10).join(decl)}

  read_file<int16_t, NUM_SAMPLES_I * NUM_ITER>("{inp}", data_iq);
{chr(10).join(load)}
  std::cout << "PASSED:  read input and RTP files" << std::endl;

  auto my_graph = xrt::graph(my_device, xclbin_uuid, "aie_dut");
  my_graph.reset();
{chr(10).join(upd)}
  std::cout << "PASSED:  {len(rtps)} RTPs transferred" << std::endl;
"""

if a.mode == "latency" and a.warm:
    body = """
  // Warm latency: WARMUP runs absorb the graph start-up of the process, then REPEATS
  // measured runs.
  static constexpr unsigned WARMUP = 1, REPEATS = 20;
  std::vector<double> wall, aie;
  try {
    for (unsigned r = 0; r < WARMUP + REPEATS; r++) {
      auto* handle = new xrt::aie::profiling(my_device);   // leaked if start() fails
      bool prof = true;
      try {
        handle->start(xrt::aie::profiling::profiling_option::io_stream_start_difference_cycles,
                      "aie_dut.gmio_in_data_iq", "aie_dut.gmio_out_data_o", 0);
      } catch (const std::exception&) { prof = false; }
      auto t0 = std::chrono::high_resolution_clock::now();
      sig_iq.async("aie_dut.gmio_in_data_iq", XCL_BO_SYNC_BO_GMIO_TO_AIE, SIG_I_BYTES, 0);
      auto sig_o_handle = sig_o.async("aie_dut.gmio_out_data_o", XCL_BO_SYNC_BO_AIE_TO_GMIO, SIG_O_BYTES, 0);
      my_graph.run(NUM_ITER);
      sig_o_handle.wait();
      my_graph.wait();
      auto t1 = std::chrono::high_resolution_clock::now();
      long long c = -1;
      if (prof) { c = handle->read(); handle->stop(); delete handle; }
      const double w = std::chrono::duration<double, std::micro>(t1 - t0).count();
      const double l = prof ? c * AIE_CLK_NS / 1000.0 : -1.0;
      std::printf("run %2u %s  AIE pipeline latency %9.2f us   Wall clock %9.2f us\\n",
                  r, r < WARMUP ? "(warm-up)" : "         ", l, w);
      if (r >= WARMUP) { wall.push_back(w); if (prof) aie.push_back(l); }
    }
  } catch (const std::exception& e) {
    std::printf("NOTE: run loop stopped after %zu measured run(s): %s\\n", wall.size(), e.what());
  }
  my_graph.end();
  auto report = [](const char* name, const std::vector<double>& v) {
    if (v.empty()) { std::printf("%-22s no samples\\n", name); return; }
    double m = 0; for (double x : v) m += x; m /= v.size();
    double q = 0; for (double x : v) q += (x - m) * (x - m);
    std::printf("%-22s n %zu  mean %9.2f  stdev %7.2f  min %9.2f  max %9.2f us\\n", name, v.size(), m,
                std::sqrt(q / v.size()), *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()));
  };
  report("SUMMARY AIE latency", aie);
  report("SUMMARY wall clock", wall);
  int am = 0; for (unsigned j = 1; j < NUM_SAMPLES_O; j++) if (data_o[j] > data_o[am]) am = j;
  std::printf("argmax %d\\n", am);
  return 0;
}
"""
elif a.mode == "latency" and a.run_first:
    body = """
  // The graph starts first and the input is sent once run() has returned, so the AIE
  // counter excludes graph start-up.
  static constexpr long SETTLE_US = @SETTLE@;   // wait after run() before sending the input
  auto* handle = new xrt::aie::profiling(my_device);   // leaked if start() fails
  bool prof = true;
  try {
    handle->start(xrt::aie::profiling::profiling_option::io_stream_start_difference_cycles,
                  "aie_dut.gmio_in_data_iq", "aie_dut.gmio_out_data_o", 0);
  } catch (const std::exception& e) {
    prof = false;
    std::printf("profiling counter unavailable (%s); wall clock only\\n", e.what());
  }
  auto t0 = std::chrono::high_resolution_clock::now();
  my_graph.run(NUM_ITER);
  auto tr = std::chrono::high_resolution_clock::now();
  if (SETTLE_US > 0) std::this_thread::sleep_for(std::chrono::microseconds(SETTLE_US));
  auto t1 = std::chrono::high_resolution_clock::now();
  sig_iq.async("aie_dut.gmio_in_data_iq", XCL_BO_SYNC_BO_GMIO_TO_AIE, SIG_I_BYTES, 0);
  auto sig_o_handle = sig_o.async("aie_dut.gmio_out_data_o", XCL_BO_SYNC_BO_AIE_TO_GMIO, SIG_O_BYTES, 0);
  sig_o_handle.wait();
  auto t2 = std::chrono::high_resolution_clock::now();
  my_graph.wait();
  long long c = -1;
  if (prof) { c = handle->read(); handle->stop(); delete handle; }
  my_graph.end();
  using us = std::chrono::duration<double, std::micro>;
  if (prof) std::printf("AIE pipeline latency (run first)  %.2f us  (%lld cycles)\\n", c * AIE_CLK_NS / 1000.0, c);
  else      std::printf("AIE pipeline latency (run first)  n/a (no profiling counter)\\n");
  std::printf("Wall clock input->output  %.2f us   run() call %.2f us   settle %.0f us   total %.2f us\\n",
              us(t2 - t1).count(), us(tr - t0).count(), us(t1 - tr).count(), us(t2 - t0).count());
  int am = 0; for (unsigned j = 1; j < NUM_SAMPLES_O; j++) if (data_o[j] > data_o[am]) am = j;
  std::printf("argmax %d\\n", am);
  return 0;
}
"""
elif a.mode == "latency":
    body = """
  // A profiling object whose start() failed aborts the process in its destructor, so it is
  // kept on the heap and leaked in that case.
  auto* handle = new xrt::aie::profiling(my_device);
  bool prof = true;
  try {
    handle->start(xrt::aie::profiling::profiling_option::io_stream_start_difference_cycles,
                  "aie_dut.gmio_in_data_iq", "aie_dut.gmio_out_data_o", 0);
  } catch (const std::exception& e) {
    prof = false;
    std::printf("profiling counter unavailable (%s); wall clock only\\n", e.what());
  }
  auto t0 = std::chrono::high_resolution_clock::now();
  sig_iq.async("aie_dut.gmio_in_data_iq", XCL_BO_SYNC_BO_GMIO_TO_AIE, SIG_I_BYTES, 0);
  auto sig_o_handle = sig_o.async("aie_dut.gmio_out_data_o", XCL_BO_SYNC_BO_AIE_TO_GMIO, SIG_O_BYTES, 0);
  my_graph.run(NUM_ITER);
  sig_o_handle.wait();
  my_graph.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  long long c = -1;
  if (prof) { c = handle->read(); handle->stop(); delete handle; }
  my_graph.end();
  if (prof) std::printf("AIE pipeline latency  %.2f us  (%lld cycles)\\n", c * AIE_CLK_NS / 1000.0, c);
  else      std::printf("AIE pipeline latency  n/a (no profiling counter)\\n");
  std::printf("Wall clock (end-to-end)  %.2f us\\n", std::chrono::duration<double, std::micro>(t1 - t0).count());
  int am = 0; for (unsigned j = 1; j < NUM_SAMPLES_O; j++) if (data_o[j] > data_o[am]) am = j;
  std::printf("argmax %d\\n", am);
  return 0;
}
"""
else:
    body = """
  auto* handle = new xrt::aie::profiling(my_device);   // leaked if start() fails
  bool prof = true;
  try {
    handle->start(xrt::aie::profiling::profiling_option::io_stream_start_to_bytes_transferred_cycles,
                  "aie_dut.gmio_out_data_o", "", SIG_O_BYTES);
  } catch (const std::exception& e) {
    prof = false;
    std::printf("profiling counter unavailable (%s); wall clock only\\n", e.what());
  }
  auto t0 = std::chrono::high_resolution_clock::now();
  sig_iq.async("aie_dut.gmio_in_data_iq", XCL_BO_SYNC_BO_GMIO_TO_AIE, SIG_I_BYTES, 0);
  auto sig_o_handle = sig_o.async("aie_dut.gmio_out_data_o", XCL_BO_SYNC_BO_AIE_TO_GMIO, SIG_O_BYTES, 0);
  my_graph.run(NUM_ITER);
  sig_o_handle.wait();
  my_graph.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  long long c = -1;
  if (prof) { c = handle->read(); handle->stop(); delete handle; }
  my_graph.end();
  const double wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  std::printf("inferences %d\\n", NUM_ITER);
  if (prof) {
    std::printf("output window %lld cycles = %.2f us\\n", c, c * AIE_CLK_NS / 1000.0);
    std::printf("interval_us %.3f   (window / (N-1))\\n", c * AIE_CLK_NS / 1000.0 / (NUM_ITER - 1));
    std::printf("throughput %.1f inf/s\\n", 1e6 / (c * AIE_CLK_NS / 1000.0 / (NUM_ITER - 1)));
  } else std::printf("interval_us n/a (no profiling counter)\\n");
  std::printf("wall clock %.1f us total, %.3f us per inference\\n", wall_us, wall_us / NUM_ITER);
  std::ofstream fo("board_out.txt");
  for (unsigned i = 0; i < NUM_ITER * NUM_SAMPLES_O; i++) fo << data_o[i] << ((i % NUM_SAMPLES_O == NUM_SAMPLES_O - 1) ? "\\n" : " ");
  std::cout << "wrote board_out.txt" << std::endl;
  return 0;
}
"""

body = body.replace("@SETTLE@", str(a.settle_us))
open(a.out, "w").write(head + body)
print(f"wrote {a.out}: mode {a.mode}, {len(rtps)} RTP updates, NUM_ITER {NITER}, input {inp}"
      + ("" if known else "  (names NOT checked)"))