# Cross-compile the host programs of one design for the Arm cores of the VCK190.
#
# system/Makefile runs it (make hosts) in the design folder after make hw, which writes
# Work/ps/c_rts/aie_control_xrt.cpp. To run it directly:
#
#   cd designs/C4-24/direct
#   make -f ../../../system/host.mk SYSROOT=<sdk>/sysroots/cortexa72-cortexa53-xilinx-linux \
#        XRT_INCLUDE=<XRT checkout>/src/runtime_src/core/include
#
# Builds host/<program>.exe for every program in host/ (PROGS selects some):
#   tput              1,248 frames: interval, throughput and board_out.txt (tput_*, out_*)
#   tput_full         12,480 frames, for the accuracy (tput_full_*, out_full_*)
#   latency_cold      one inference per process, including graph start; run 5 times (lat_*)
#   latency_pipeline  one inference per process, graph started first; run 21 times (latrf_*)
#   latency_warm      one warm-up and 20 measured inferences in one process (latwarm_*)
# The names in brackets are the files in results/board/. Each program takes the xclbin as
# its only argument.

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
