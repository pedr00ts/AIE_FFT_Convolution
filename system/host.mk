# host.mk -- cross-compile the host programs of one design for the Arm cores of the VCK190.
#
# system/Makefile runs it (make hosts) in the design folder, after the board compile of the
# design (make hw), which writes the control code the programs link with,
# Work/ps/c_rts/aie_control_xrt.cpp. It can also be run there directly:
#
#   cd designs/C4-24/direct
#   make -f ../../../system/host.mk SYSROOT=<sdk>/sysroots/cortexa72-cortexa53-xilinx-linux \
#        XRT_INCLUDE=<XRT checkout>/src/runtime_src/core/include
#
# This builds host/<program>.exe for every program in host/ (PROGS selects some of them).
# All five are written by generate/gen_host.py:
#   tput              1,248 frames from data/data_iq_board.txt: interval, throughput and
#                     board_out.txt                          (results/board/tput_*, out_*)
#   tput_full         the 12,480 frames of full/data_iq_board.txt, for the accuracy
#                                                            (results/board/tput_full_*, out_full_*)
#   latency_cold      one inference per process, including the start of the graph;
#                     run 5 times                            (results/board/lat_*)
#   latency_pipeline  one inference per process, the graph started before the input
#                     ("run first"); run 21 times, the first dropped (results/board/latrf_*)
#   latency_warm      one warm-up and 20 measured inferences in one process
#                                                            (results/board/latwarm_*)
# The frame files come from analysis/board_eval.py make (system/Makefile, make frames).
# Each takes the xclbin as its only argument and reads the RTP files from data/.

REPO        ?= ../../..
KERNELS     ?= $(REPO)/kernels
DSPLIB_ROOT ?= /tools/Xilinx/Model_Composer/2024.2/tps/xf_dsp
SYSROOT     ?= $(error set SYSROOT to the sysroot of the PetaLinux SDK)
XRT_INCLUDE ?= $(error set XRT_INCLUDE to the core/include folder of an XRT source checkout)
CXX_AARCH64 ?= aarch64-xilinx-linux-g++
PROGS       ?= $(basename $(notdir $(wildcard host/*.cpp)))
CTRL        := Work/ps/c_rts/aie_control_xrt.cpp

# The sysroot ships no XRT headers, so they come from the XRT sources. The build machine's
# own /usr/include is left out: it would mix x86 headers into the aarch64 build.
INCLUDES    := -I$(SYSROOT)/usr/include -I$(XRT_INCLUDE) -I$(SYSROOT)/usr/include/xaiengine \
               -I$(XILINX_VITIS)/aietools/include -I. -I./data \
               $(addprefix -I,$(wildcard $(KERNELS)/*)) \
               -I$(DSPLIB_ROOT)/L1/include/aie -I$(DSPLIB_ROOT)/L1/src/aie -I$(DSPLIB_ROOT)/L2/include/aie
CXXFLAGS    := -O -Wall -std=c++17 -pthread --sysroot=$(SYSROOT)
LDFLAGS     := -L$(SYSROOT)/usr/lib -L$(XILINX_VITIS)/aietools/lib/aarch64.o \
               -ladf_api_xrt -lxaiengine -lxrt_core -lxrt_coreutil --sysroot=$(SYSROOT)

.PHONY: all clean
all: $(addprefix host/,$(addsuffix .exe,$(PROGS)))

host/%.exe: host/%.cpp $(CTRL)
	$(CXX_AARCH64) $(CXXFLAGS) $< $(CTRL) $(INCLUDES) $(LDFLAGS) -o $@

clean:
	rm -f host/*.exe
