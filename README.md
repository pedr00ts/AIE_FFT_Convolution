# aie-fft-convolution

Direct and FFT convolution layers for convolutional neural networks on the AMD Versal AI
Engines.

Each convolution layer of a network runs on the AI Engines of the VC1902 (VCK190 board) in
one of two ways: as a direct convolution, split over many kernel instances, or as an
overlap-save FFT convolution, in which every block of the input goes through a forward FFT,
a pointwise product with the spectrum of the filters and an inverse FFT. The repository
holds the kernels of both, the generators that build the AIE graph of a trained network
from them, the ten designs measured on the board, and the scripts and records of those
measurements.

This is the work of Chapter 4 of the master's dissertation *Aceleração de Funções no Edge
6G: Algoritmos de Convolução e Mapeamento Automático de Tiles em AI Engines da AMD Versal*
(Pedro Tomasetto Sugiyama, Universidade de Aveiro, 2026).

## Layout

```
kernels/      AIE kernels and their graph classes, one folder per kernel
generate/     generators: weights and test vectors, AIE graphs, host programs, placement
designs/      the ten designs of Table 4.6, designs/<network>/<design>/
networks/     the three trained networks: architecture, Keras model and float32 weights
model/        training, evaluation subsets, and the float and integer models of a network
analysis/     comparison with the models, board scoring, profiles, the thesis tables
results/      board measurements and model scores of the dissertation
system/       link, host programs and SD card image of a design for the board
```

## Networks

The networks classify the 24 modulations of RadioML 2018.01A from frames of 1,024 I/Q
samples. They keep the structure of the AMD RadioML reference design: stages of a
one-dimensional convolution and a max pooling, then three dense layers (64, 64 and 24
units). All have 24 filters per convolution.

| Network | Convolutions | Kernel sizes |
| --- | --- | --- |
| C4-24 | w1, w3, w5, w7 | 7, 7, 7, 7 |
| C3-24-K15 | w1, w3, w5 | 15, 15, 11 |
| C3-24-K31 | w1, w3, w5 | 31, 31, 31 |

`networks/<name>/` holds `arch.json`, the options the network was trained with,
`models/best_model.keras`, the trained model, and `weights/*_f32.npy`, the weights and
biases of every layer, which the generators read.

## Designs

| Network | Design | Folder | Results |
| --- | --- | --- | --- |
| C4-24 | Direct | `designs/C4-24/direct` | `d24_xe` |
| C4-24 | Sync FFT | `designs/C4-24/fft-sync` | `d24_fft_rnd` |
| C4-24 | Async frontends | `designs/C4-24/fft-async-frontends` | `d24_sr` |
| C4-24 | Async FFT | `designs/C4-24/fft-async` | `d24_m1` |
| C3-24-K15 | Direct | `designs/C3-24-K15/direct` | `f24_xe` |
| C3-24-K15 | Sync FFT | `designs/C3-24-K15/fft-sync` | `f24_fft_rnd` |
| C3-24-K15 | Async FFT | `designs/C3-24-K15/fft-async` | `f24_m1` |
| C3-24-K31 | Direct | `designs/C3-24-K31/direct` | `k31_xe` |
| C3-24-K31 | Sync FFT | `designs/C3-24-K31/fft-sync` | `k31_fft` |
| C3-24-K31 | Async FFT | `designs/C3-24-K31/fft-async` | `k31_m1` |

The last column is the suffix of the design's files in `results/board/`.

**Direct.** Each convolution layer is divided into instances over its output channels (w1
in 2, w3 in 24, w5 in 12 and, in C4-24, w7 in 6), each receiving the layer input by stream
multicast.
A layer whose firing holds only part of the frame takes its exact-edge kernels
(`conv1d_template_xe`, `conv1d_w1_xe`), fed by a framer that appends the first samples of
the next firing, so the firings together compute the convolution of the whole frame.

**FFT.** Every convolution is an overlap-save FFT layer: frontends frame the input into
blocks, the DSP Library FFT transforms each block, pointwise kernels multiply it by the
spectra of the filters of their share of the output channels, the inverse FFT returns to
time, and the save kernels discard the wraparound samples, add the bias and apply ReLU.
The three FFT variants compute the same values and differ in how data leaves the frontends
and the save kernels:

- *Sync FFT*: frontends and save kernels exchange whole inferences in buffers.
- *Async frontends*: the frontends release each block to the forward FFT as soon as it is
  framed (asynchronous buffers, `kernels/fft_async/`).
- *Async FFT*: the save kernels also release each 128-sample chunk as soon as it is
  complete, except in w1.

Each design folder holds what was built for the board: the generated graph
(`radioml_top_graph.h`) and application (`radioml_top_app.cpp`), the headers and RTP files
written by `gen_vectors.py` (`data/`, `act_shifts_top.h`, `arch_top.h`, the dense headers),
the placement of the board build (`placement.aiecst`), `aie.cfg`, the host programs
(`host/`) and a Makefile. `data/` also holds the test vectors of the simulations:
`data_iq.txt`, the 624 calibration frames at the input scale, `data_o.txt`, the outputs of
the float network for them, and `pred_*.txt`, the classes the float, integer direct and
integer FFT models give them. The kernels come from `kernels/`. C3-24-K31/direct keeps its own copies of the
convolution kernels, extended to kernel sizes up to 31; the design folder comes first in
the include path, so they replace the shared ones for that design only.



## Requirements

- AMD Vitis 2024.2 with the AI Engine tools (`v++`, `x86simulator`, `aiesimulator`), and the
  DSP Library of the AMD Vitis Libraries 2024.2 for the FFT designs. `DSPLIB_ROOT` in the
  Makefiles points at its `dsp` folder.
- Python 3.10 or later with the packages in `requirements.txt`. TensorFlow is needed only by
  `model/`.
- For the board: a VCK190, the VCK190 base platform and the Versal common image 2024.2 with
  its SDK, and the XRT sources, for the host programs.

```
source <Vitis install>/2024.2/settings64.sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The dataset is RadioML 2018.01A (DeepSig, distributed under CC BY-NC-SA 4.0), which is not
included. `RADIOML_DATA` names the folder holding:

| File | Content |
| --- | --- |
| `GOLD_XYZ_OSC.0001_1024.hdf5`, `classes-fixed.json` | the dataset, for training |
| `calib.hdf5` | 624 calibration frames, one for each modulation at each of the 26 SNR levels |
| `eval.hdf5` | 12,480 evaluation frames from the test split, 20 for each modulation and SNR |

`model/make_eval_subsets.py` draws `calib.hdf5` and `eval.hdf5` from the 20% test split
of `train.py`, so no network was trained on their frames; its default seed gives the
subsets of the dissertation. The calibration frames set the input scale and the shifts of
every layer; the evaluation frames give the accuracies of the dissertation.

## Building a design

From a design folder:

```
make gen        # data/, headers, graph and application from the trained network
make x86all     # functional simulation, compared with the integer model
make simall     # timing simulation with per-kernel profiles
make timing     # timing simulation for the interval
make hw         # libadf.a for the board, with GMIO ports
```

The shipped files are the output of `make gen`, which needs `RADIOML_DATA`. The simulators
use file-fed PLIO ports (`USE_PLIO`), the board GMIO ports driven by the host. Every target
compiles with the kernel placement of the board build, `placement.aiecst`; `PINS=` leaves
the placement to the compiler.

The Async FFT designs of C4-24 and C3-24-K31 also pin the input buffers of their save
kernels away from the last 512 bytes of a tile: every build in which one of these buffers
ended at the end of a tile's data memory deadlocked. `generate/pin_regroups.py` writes these
`location<buffer>` lines into the application from the `Map_Report.csv` of a first build;
`make gen` writes the application without them.

## Running a design on the board

After `make hw`, `system/Makefile` builds the SD card image of a design:

```
python3 analysis/board_eval.py make --eval $RADIOML_DATA/eval.hdf5 \
    --calib designs/C4-24/direct/data/calib.json --per-cell 2 --out board_set
python3 analysis/board_eval.py make --eval $RADIOML_DATA/eval.hdf5 \
    --calib designs/C4-24/direct/data/calib.json --per-cell 20 --out board_set_full
cd system
make frames DESIGN=C4-24/direct FRAMES=../board_set FULL_FRAMES=../board_set_full
make hosts  DESIGN=C4-24/direct XRT_INCLUDE=<XRT checkout>/src/runtime_src/core/include
make sd     DESIGN=C4-24/direct
```

The frame sets are the same for every design, which share one input scale. `make hosts`
cross-compiles the five host programs of the design (`system/host.mk` describes them), and
`make sd` links the graph to the VCK190 base platform and packages the programs, `data/`
and the frames into `system/build/<design>/sd_card/sd_card.img`. Write the image to a card
and boot the board from it (SW1 = ON, OFF, OFF, OFF); then, as root:

```
mount /dev/mmcblk0p1 /mnt && cd /mnt
export XCL_EMULATION_MODE=hw
./tput.exe dut.xclbin | tee tput.txt && cp board_out.txt out.txt
./latency_warm.exe dut.xclbin | tee latwarm.txt
for i in $(seq 21); do ./latency_pipeline.exe dut.xclbin | grep -E "AIE pipeline|Wall clock"; done | tee latrf.txt
for i in $(seq 5);  do ./latency_cold.exe dut.xclbin     | grep -E "AIE pipeline|Wall clock"; done | tee lat.txt
./tput_full.exe dut.xclbin | tee tput_full.txt && cp board_out.txt out_full.txt
```

A run that ends with "Graph 0 has been opened with primary context" found a graph left open
by an earlier run that crashed: reboot and repeat it.

## The measurements of the dissertation

```
python3 analysis/thesis_tables.py
```

prints Tables 4.5 and 4.6 from `results/board/`, and checks that the asynchronous designs
give exactly the outputs of the synchronous ones.

| Folder | Content |
| --- | --- |
| `results/board/` | host output of each design: `tput_*` (1,248 frames: interval and throughput), `tput_full_*` (12,480 frames), `lat_*` (5 cold runs), `latrf_*` (21 run-first runs) and `latwarm_*` (one warm-up and 20 runs), `out_*` and `out_full_*` (the 24 outputs of every frame) |
| `results/frames/` | the frames of the two runs: row, index in `eval.hdf5`, class, SNR |
| `results/model/` | `quant_eval.py` scores of the float, integer direct and integer FFT models, with their predictions for every evaluation frame |

The interval is measured by the AIE counters over 1,247 consecutive inferences, and the
latency is the mean of the "run first" counter over the last 20 of 21 runs. The other
scripts of `analysis/` compare a board run with its integer model (`board_eval.py`,
`mcnemar_model.py`), two board runs with each other (`mcnemar_hw.py`, `snr_table.py`), and
the FFT kernels with the integer model layer by layer (`add_taps.py`, `per_layer.py`,
`fft_emul.py`).

## The networks

```
python3 model/train.py --tag C4-24 --filters 24 --kernels 7,7,7,7,0,0,0
python3 model/quant_eval.py --run networks/C4-24 --out quant_C4-24
python3 model/eval_snr.py --runs networks/C4-24 networks/C3-24-K15 networks/C3-24-K31
```

`train.py` writes `runs/<tag>/`, of which `networks/<name>/` keeps `arch.json`, the model
and the weights; its docstring has the commands of the three networks and of the 8-filter
networks (C3-8, C3-8-K15, C3-8-K31, C2-8, C2-8-K15, C2-8-K31 and C4-8). `quant_eval.py`
calibrates the integer network as `gen_vectors.py` does and scores the float, direct and FFT
versions on the evaluation frames (`results/model/`). `--nfft full` computes each layer
with a single transform covering its whole input instead of overlap-save blocks,
`--cint32-layer all` keeps the spectra and products in 32 bits, and `--arith dsplib` runs the
transforms in the stage-by-stage fixed-point arithmetic of the DSP Library
(`model/fft_fixed.py`, shared with `analysis/fft_emul.py`) instead of exact transforms rounded
once. `eval_snr.py` gives the accuracy of
the float networks at every SNR.

## Citation

The layers and designs are described in the letter *Optimization of AIE-oriented CNN
Accelerators for Edge Network Functions*, submitted to IEEE Embedded Systems Letters. If you
use them, please cite:

```bibtex
@unpublished{sugiyama2026fftconv,
  author = {Sugiyama, Pedro T. and Coutinho, F{\'a}bio D. L. and Oliveira, Arnaldo S. R.},
  title  = {Optimization of {AIE}-oriented {CNN} Accelerators for Edge Network Functions},
  note   = {Submitted to IEEE Embedded Systems Letters},
  year   = {2026}
}
```

## Licence

MIT, see `LICENSE`. The files derived from the AMD RadioML reference design, the dense and
pooling kernels, `read_file.h`, `ceil_constexpr.h`, the `aie.cfg` files and
`system/system.cfg`, keep or cite its MIT notice. The dataset is not covered by this licence.
