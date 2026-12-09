# fft_full_parts -- unit test of the full-FFT designs' kernels, each on its own PLIO ports:
#   ya..yt  fft_pw_cascade chains of 3 kernels: 8- or 4-lane cascade transfers, saturation
#           left as is or set explicitly (expected values: data/gold_chain.txt)
#   yc      DSP Library inverse FFT taking 4 blocks of 1,024 per firing (x86 against aiesim)
#   yf      fft_frontend_ch_async with one channel and one block (data/gold_front.txt)
#   yv      fft_save_regroup_async with 4 channels and one block (data/gold_save.txt)
#
#   make test      data, x86 simulation, AI Engine compile and simulation, comparison
#   make compare   only the comparison of the last runs
REPO        ?= ../../..
KERNELS     ?= $(REPO)/kernels
DSPLIB_ROOT ?= /tools/Xilinx/Model_Composer/2024.2/tps/xf_dsp
PART        ?= xcvc1902-vsva2197-2MP-e-S
INCLUDES    := --include=. --include=$(KERNELS)/utility --include=$(KERNELS)/fft_async \
               --include=$(KERNELS)/fft_full \
               --include=$(DSPLIB_ROOT)/L1/include/aie --include=$(DSPLIB_ROOT)/L1/src/aie \
               --include=$(DSPLIB_ROOT)/L2/include/aie
AIE_FLAGS   := --part=$(PART) test_app.cpp --aie.output-archive=libadf.a $(INCLUDES) --aie.stacksize=1024

.PHONY: test data x86 aie compare clean
test: clean data x86 aie compare
data:
	python3 gen_data.py
x86:
	v++ --compile --config aie.cfg --mode aie --target=x86sim $(AIE_FLAGS) 2>&1 | tee log_x86
	x86simulator --pkg-dir=./Work 2>&1 | tee -a log_x86
aie:
	v++ --compile --config aie.cfg --mode aie --target=hw $(AIE_FLAGS) 2>&1 | tee log_aie
	aiesimulator --pkg-dir=./Work 2>&1 | tee -a log_aie
compare:
	python3 compare.py
clean:
	rm -rf .Xil Work libadf.a aiesimulator_output* x86simulator_output* log_x86 log_aie *.log \
	       temp .crashReporter pl_sample_counts* ISS_RPC_SERVER_PORT .AIE_SIM_CMD_LINE_OPTIONS
