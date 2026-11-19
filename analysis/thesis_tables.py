#!/usr/bin/env python3
"""
thesis_tables.py -- Tables 4.5 and 4.6 of the dissertation from the board results.

    python3 analysis/thesis_tables.py [--results results]

Table 4.6: interval and throughput from the 1,248-frame throughput run, and latency as the
mean of the run-first AIE counter over 20 runs (the first of 21 dropped).
Table 4.5: accuracy of every design over the 12,480 evaluation frames, and the exact
McNemar test between the direct and FFT designs of each network. It also checks that the
asynchronous designs produce exactly the outputs of the synchronous ones.
"""
import argparse, csv, math, os, re, statistics as st

import numpy as np

# Thesis row -> suffix of the files in results/board.
DESIGNS = [
    ("C4-24", "Direct", "d24_xe"),
    ("C4-24", "Sync FFT", "d24_fft_rnd"),
    ("C4-24", "Async frontends", "d24_sr"),
    ("C4-24", "Async FFT", "d24_m1"),
    ("C3-24-K15", "Direct", "f24_xe"),
    ("C3-24-K15", "Sync FFT", "f24_fft_rnd"),
    ("C3-24-K15", "Async FFT", "f24_m1"),
    ("C3-24-K31", "Direct", "k31_xe"),
    ("C3-24-K31", "Sync FFT", "k31_fft"),
    ("C3-24-K31", "Async FFT", "k31_m1"),
]
NUM = r"(-?\d+(?:\.\d+)?)"


def read(folder, kind, d):
    with open(os.path.join(folder, f"{kind}_{d}.txt"), errors="replace") as fh:
        return fh.read()


def predictions(path):
    vals = [int(t) for ln in open(path) for t in ln.split() if re.fullmatch(r"-?\d+", t)]
    return np.array(vals).reshape(-1, 24).argmax(axis=1)


def mcnemar_exact(only_a, only_b):
    n = only_a + only_b
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = ap.parse_args()
    board = os.path.join(a.results, "board")

    print("Table 4.6: board throughput and latency")
    print(f"  {'Network':<10} {'Design':<16} {'Interval (us)':>13} {'Throughput (inf/s)':>19} {'Latency (us)':>13}")
    for net, name, d in DESIGNS:
        t = read(board, "tput", d)
        interval = float(re.search(r"interval_us\s+" + NUM, t).group(1))
        tput = float(re.search(r"throughput\s+" + NUM, t).group(1))
        runs = [float(x) for x in re.findall(r"AIE pipeline latency \(run first\)\s+" + NUM + " us",
                                             read(board, "latrf", d))][1:]
        print(f"  {net:<10} {name:<16} {interval:>13.2f} {tput:>19.0f} {st.mean(runs):>13.1f}"
              f"   (sd {st.stdev(runs):.2f} over {len(runs)} runs)")

    frames = list(csv.DictReader(open(os.path.join(a.results, "frames", "frames_12480.csv"))))
    y = np.array([int(r["true"]) for r in frames])
    snr = np.array([int(r["snr"]) for r in frames])
    pred = {d: predictions(os.path.join(board, f"out_full_{d}.txt")) for _, _, d in DESIGNS}

    print("\nTable 4.5: accuracy on the board over the 12,480 evaluation frames")
    print(f"  {'Network':<10} {'Direct (%)':>10} {'FFT (%)':>8} {'Difference':>10} "
          f"{'Only direct':>11} {'Only FFT':>9} {'p':>10}   (at SNR >= 0 dB: direct, FFT)")
    for net in ("C4-24", "C3-24-K15", "C3-24-K31"):
        dd = next(d for n, k, d in DESIGNS if n == net and k == "Direct")
        df = next(d for n, k, d in DESIGNS if n == net and k == "Sync FFT")
        rd, rf = pred[dd] == y, pred[df] == y
        only_d, only_f = int((rd & ~rf).sum()), int((~rd & rf).sum())
        hi = snr >= 0
        print(f"  {net:<10} {100 * rd.mean():>10.2f} {100 * rf.mean():>8.2f} "
              f"{100 * (rf.mean() - rd.mean()):>+10.2f} {only_d:>11} {only_f:>9} "
              f"{mcnemar_exact(only_d, only_f):>10.3g}   ({100 * rd[hi].mean():.2f}, {100 * rf[hi].mean():.2f})")

    print("\nAsynchronous designs against the synchronous FFT design of the same network")
    for net, name, d in DESIGNS:
        if name.startswith("Async"):
            ref = next(x for n, k, x in DESIGNS if n == net and k == "Sync FFT")
            same = np.array_equal(pred[d], pred[ref])
            print(f"  {net:<10} {name:<16} {'identical predictions' if same else 'DIFFERENT predictions'}")


if __name__ == "__main__":
    main()
