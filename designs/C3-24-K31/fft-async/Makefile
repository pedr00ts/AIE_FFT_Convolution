# C3-24-K31, fft-async design, as built for the VCK190 in Chapter 4.
#
#   make gen        regenerate data/, the headers, graph and application from the trained
#                   network (needs RADIOML_DATA with calib.hdf5; the shipped files are
#                   these commands' output)
#   make hw         compile for the board: libadf.a with GMIO ports, for system/Makefile
#   make x86all     functional simulation (PLIO, file-fed), then compare with the integer model
#   make simall     timing simulation with profiling (per-kernel cycles)
#   make timing     timing simulation without profiling, for the interval
#
# placement.aiecst holds the placement of the kernels in the board build, and every target
# compiles with it; PINS= (empty) leaves the placement to the compiler.
#
# The application also pins the input buffers of the save kernels away from the last
# 512 bytes of their tiles (location<buffer> lines); pin_regroups.py writes them from the
# Map_Report.csv of a first build, and make gen writes the application without them:
#   python3 $(REPO)/generate/pin_regroups.py Work/reports/Map_Report.csv radioml_top_app.cpp
#
# DSPLIB_ROOT must point at the dsp folder of the AMD Vitis Libraries 2024.2.

# The recipes pipe the tools through tee; pipefail keeps their exit status.
SHELL       := /bin/bash
.SHELLFLAGS := -o pipefail -c

REPO        ?= ../../..
KERNELS     ?= $(REPO)/kernels
DSPLIB_ROOT ?= /tools/Xilinx/Model_Composer/2024.2/tps/xf_dsp
GV_SUBSET   ?= $(RADIOML_DATA)/calib.hdf5
PART        ?= xcvc1902-vsva2197-2MP-e-S
MY_APP      := radioml_top_app
WORK_DIR    := ./Work

# 1024 B global stack; the FFT pointwise kernels set larger stacks of their own.
AIE_STACK   ?= 1024
AIE_EXTRA   ?= --aie.stacksize=$(AIE_STACK)
PINS        ?= placement.aiecst
ifneq ($(PINS),)
AIE_EXTRA   += --aie.constraints=$(abspath $(PINS))
endif

# Search order matters: the compiler looks in these folders, in this order, for headers and
# for source() files, so the design's own copies in . and ./data come first.
INCLUDES    := --include=. \
               --include=./data \
               --include=$(KERNELS)/utility \
               --include=$(KERNELS)/max_pool1d_template \
               --include=$(KERNELS)/dense_w16 \
               --include=$(KERNELS)/dense_w17 \
               --include=$(KERNELS)/dense_w18 \
               --include=$(KERNELS)/fft_frontend_w1 \
               --include=$(KERNELS)/fft_frontend_ch \
               --include=$(KERNELS)/concat_spectrum \
               --include=$(KERNELS)/fft_save_regroup \
               --include=$(KERNELS)/fft_async \
               --include=$(DSPLIB_ROOT)/L1/include/aie \
               --include=$(DSPLIB_ROOT)/L1/src/aie \
               --include=$(DSPLIB_ROOT)/L2/include/aie

AIE_FLAGS   := --part=$(PART) $(MY_APP).cpp --aie.output-archive=libadf.a $(INCLUDES) $(AIE_EXTRA)
# Selects the application's file-fed PLIO ports for the simulators.
SIM_IO      := --aie.Xpreproc=-DUSE_PLIO

.PHONY: help gen hw x86all x86com x86sim simall timing aiecom sim profile check clean

help:
	@sed -n '3,9p' Makefile

gen:
	GV_SUBSET=$(GV_SUBSET) python3 $(REPO)/generate/gen_vectors.py --run $(REPO)/networks/C3-24-K31 --fft
	python3 $(REPO)/generate/gen_fft_graph.py --run $(REPO)/networks/C3-24-K31 --variant async --fft-reps --sync-regroups-in w1 --stack w1=14336 --spec-fifo 2048 --iterations 8 --io gmio --out .

hw:
	v++ --compile --config aie.cfg --mode aie --target=hw $(AIE_FLAGS) 2>&1 | tee log

x86all: clean x86com x86sim
x86com:
	v++ --compile --config aie.cfg --mode aie --target=x86sim $(AIE_FLAGS) $(SIM_IO) 2>&1 | tee log
x86sim:
	x86simulator --pkg-dir=$(WORK_DIR) 2>&1 | tee -a log
	python3 $(REPO)/analysis/compare_radioml_top.py --impl fft --got x86simulator_output/data/data_o.txt

simall: clean aiecom profile
timing: clean aiecom sim
aiecom:
	v++ --compile --config aie.cfg --mode aie --target=hw $(AIE_FLAGS) $(SIM_IO) 2>&1 | tee log
sim:
	aiesimulator --pkg-dir=$(WORK_DIR) 2>&1 | tee -a log
profile:
	aiesimulator --pkg-dir=$(WORK_DIR) --profile 2>&1 | tee -a log
	python3 $(REPO)/analysis/read_cycles.py $(MY_APP)

clean:
	rm -rf .Xil $(WORK_DIR) libadf.a aiesimulator_output* x86simulator_output* log \
	       *.xpe *.db *.log vitis_analyzer* temp .crashReporter pl_sample_counts* \
	       ISS_RPC_SERVER_PORT .AIE_SIM_CMD_LINE_OPTIONS
