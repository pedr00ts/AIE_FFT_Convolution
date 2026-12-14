# AIE_FFT_Convolution

Direct and FFT convolution layers for convolutional neural networks on the AMD Versal AI
Engines, with the designs measured on the VCK190 board.

Each convolution layer runs on the AI Engines of the VC1902 in one of three ways:

- **Direct**: the layer is divided into kernel instances over its output channels.
- **Overlap-save FFT**: each block of the input goes through a forward FFT, a pointwise
  product with the spectra of the filters and an inverse FFT.
- **Full-length FFT**: one transform covers the whole input of each channel, with no block
  algorithm.

The repository holds the kernels, the generators that build the AIE graph of a trained
network from them, the designs, and the scripts and records of the measurements. It is the
work of Chapter 4 of the master's dissertation *Aceleração de Funções no Edge 6G: Algoritmos
de Convolução e Mapeamento Automático de Tiles em AI Engines da AMD Versal* (Pedro Tomasetto
Sugiyama, Universidade de Aveiro, 2026).

## Layout

```
kernels/      AIE kernels and their graph classes, one folder per kernel
generate/     generators: weights and test vectors, AIE graphs, host programs, placement
designs/      the designs, designs/<network>/<design>/, and kernel unit tests (designs/test/)
networks/     the trained networks: architecture, Keras model and float32 weights
model/        training, evaluation subsets, and the float and integer models of a network
analysis/     comparison with the models, board scoring, profiles, the dissertation tables
results/      board measurements and model scores
system/       link, host programs and SD card image of a design for the board
```

## Networks

The networks classify the 24 modulations of RadioML 2018.01A from frames of 1,024 I/Q
samples. They keep the structure of the AMD RadioML reference design: stages of a
one-dimensional convolution and a max pooling, then three dense layers (64, 64 and 24 units).

| Network | Filters | Convolutions | Kernel sizes |
| --- | --- | --- | --- |
| C4-24 | 24 | w1, w3, w5, w7 | 7, 7, 7, 7 |
| C3-24-K15 | 24 | w1, w3, w5 | 15, 15, 11 |
| C3-24-K31 | 24 | w1, w3, w5 | 31, 31, 31 |
| C4-8 | 8 | w1, w3, w5, w7 | 7, 7, 7, 7 |
| C3-8 | 8 | w1, w3, w5 | 7, 7, 7 |
| C3-8-K15 | 8 | w1, w3, w5 | 15, 15, 11 |
| C3-8-K31 | 8 | w1, w3, w5 | 31, 31, 31 |
| C2-8 | 8 | w1, w3 | 7, 7 |
| C2-8-K15 | 8 | w1, w3 | 15, 15 |
| C2-8-K31 | 8 | w1, w3 | 31, 31 |

`networks/<name>/` holds `arch.json` (the training options), `models/best_model.keras` and
`weights/*_f32.npy`, the weights and biases the generators read.

## Designs

The ten designs of the 24-filter networks are those measured on the board in the
dissertation (Table 4.6):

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

Every 8-filter network has a direct design (`direct`), an overlap-save FFT design
(`fft-async`) and a full-length FFT design (`fft-full`). C3-8 also has `fft-sync`, and
`fft-async-w1db`, which double-buffers the input of the w1 save kernels (`--regroup-db`).

**Direct.** Each convolution layer is divided into instances over its output channels, each
receiving the layer input by stream multicast. A layer fired more than once per inference
uses the exact-edge kernels (`conv1d_template_xe`, `conv1d_w1_xe`), fed by a framer that
appends the first samples of the next firing, so the firings together compute the
convolution of the whole frame.

**Overlap-save FFT.** Frontends frame the input into blocks, the DSP Library FFT transforms
each block, pointwise kernels multiply it by the spectra of the filters of their share of the
output channels, the inverse FFT returns to time, and the save kernels discard the wraparound
samples, add the bias and apply ReLU. The variants compute the same values and differ in how
data leaves the frontends and the save kernels:

- *Sync FFT*: frontends and save kernels exchange whole inferences in buffers.
- *Async frontends*: the frontends release each block to the forward FFT as soon as it is
  framed (`kernels/fft_async/`).
- *Async FFT*: the save kernels also release each 128-sample chunk as soon as it is complete,
  except in w1.

**Full-length FFT.** Each input channel has its own frontend and forward transform. Chains of
`fft_pw_cascade` kernels, one per input channel, sum the products over the input channels
along the cascade, and each chain ends in an inverse transform and a save kernel.

A design folder holds the generated graph (`radioml_top_graph.h`) and application
(`radioml_top_app.cpp`), the headers and RTP files written by `gen_vectors.py` (`data/`,
`act_shifts_top.h`, `arch_top.h`, the dense headers), `aie.cfg`, the host programs (`host/`)
and a Makefile; the designs built for the board also hold their kernel placement,
`placement.aiecst`. `data/` holds the test vectors of the simulations: `data_iq.txt`, the 624
calibration frames, `data_o.txt`, the outputs of the float network for them, and `pred_*.txt`,
the classes the float and integer models give them. The kernels come from `kernels/`, except
in the direct designs of the K31 networks, which keep copies of the convolution kernels
extended to kernel sizes up to 31.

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
| `eval.hdf5` | 12,480 evaluation frames, 20 for each modulation and SNR |

`model/make_eval_subsets.py` draws `calib.hdf5` and `eval.hdf5` from the 20% test split of
`train.py`, so no network was trained on their frames; its default seed gives the subsets of
the dissertation. The calibration frames set the input scale and the shifts of every layer,
and the evaluation frames give the accuracies.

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
use file-fed PLIO ports (`USE_PLIO`), the board GMIO ports driven by the host. In the designs
with a `placement.aiecst`, every target compiles with that placement; `PINS=` leaves it to
the compiler.

In the Async FFT designs of C4-24 and C3-24-K31, every build in which the input buffer of a
save kernel ended at the end of a tile's data memory deadlocked. Their applications pin these
buffers away from the last 512 bytes of a tile: `generate/pin_regroups.py` writes the
`location<buffer>` lines from the `Map_Report.csv` of a first build, and `make gen` writes
the application without them.

`designs/run_queue.sh` generates, simulates and times a list of designs in turn, and
`designs/board_build.sh` builds their SD card images.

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

The frame sets are the same for every design. `make hosts` cross-compiles the five host
programs of the design (`system/host.mk`), and `make sd` links the graph to the VCK190 base
platform and packages the programs, `data/` and the frames into
`system/build/<design>/sd_card/sd_card.img`. Write the image to a card and boot the board
from it (SW1 = ON, OFF, OFF, OFF); then, as root:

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

## Results

```
python3 analysis/thesis_tables.py
```

prints Tables 4.5 and 4.6 of the dissertation from `results/board/`, and checks that the
asynchronous designs give exactly the outputs of the synchronous ones.

| Folder | Content |
| --- | --- |
| `results/board/` | host output of each 24-filter design: `tput_*` (1,248 frames: interval and throughput), `tput_full_*` (12,480 frames), `lat_*` (5 cold runs), `latrf_*` (21 run-first runs), `latwarm_*` (one warm-up and 20 runs), `out_*` and `out_full_*` (the 24 outputs of every frame) |
| `results/frames/` | the frames of the two runs: row, index in `eval.hdf5`, class, SNR |
| `results/model/` | `quant_eval.py` scores of the float and integer models of every network, with the predictions of the 24-filter networks for every evaluation frame |

The interval is measured by the AIE counters over 1,247 consecutive inferences, and the
latency is the mean of the run-first counter over the last 20 of 21 runs. The other scripts
of `analysis/` compare a board run with its integer model (`board_eval.py`,
`mcnemar_model.py`), two board runs with each other (`mcnemar_hw.py`, `snr_table.py`), and
the FFT kernels with the integer model layer by layer (`add_taps.py`, `per_layer.py`,
`fft_emul.py`).

## Training and evaluating the networks

```
python3 model/train.py --tag C4-24 --filters 24 --kernels 7,7,7,7,0,0,0
python3 model/quant_eval.py --run networks/C4-24 --out quant_C4-24
python3 model/eval_snr.py --runs networks/C4-24 networks/C3-24-K15 networks/C3-24-K31
```

`train.py` writes `runs/<tag>/`, of which `networks/<name>/` keeps `arch.json`, the model and
the weights; its docstring has the command of every network. `quant_eval.py` calibrates the
integer network as `gen_vectors.py` does and scores the float, direct and FFT versions on the
evaluation frames. `--nfft full` computes each layer with a single transform,
`--cint32-layer all` keeps the spectra and products in 32 bits, and `--arith dsplib` computes
the transforms stage by stage in the fixed-point arithmetic of the DSP Library
(`model/fft_fixed.py`). `eval_snr.py` gives the accuracy of the float networks at every SNR.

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

MIT, see `LICENSE`. The files derived from the AMD RadioML reference design (the dense and
pooling kernels, `read_file.h`, `ceil_constexpr.h`, the `aie.cfg` files and
`system/system.cfg`) keep or cite its MIT notice. The dataset is not covered by this licence.
