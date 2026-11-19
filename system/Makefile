# Makefile -- the SD card image of one design for the VCK190, after its board compile.
#
#   cd designs/C4-24/direct && make hw          # libadf.a with GMIO ports
#   cd ../../../system
#   make frames DESIGN=C4-24/direct FRAMES=<board_set> FULL_FRAMES=<board_set_full>
#   make hosts  DESIGN=C4-24/direct XRT_INCLUDE=<XRT checkout>/src/runtime_src/core/include
#   make sd     DESIGN=C4-24/direct
#
#   make frames     copy the input frames into the design: data/data_iq_board.txt (1,248)
#                   and full/data_iq_board.txt (12,480), from the folders FRAMES and
#                   FULL_FRAMES written by analysis/board_eval.py make
#   make host-src   rewrite the five host programs of the design (designs/<design>/host/)
#                   from its compiled graph; generate/gen_host.py checks every RTP port
#                   against Work/ps/c_rts/aie_control_xrt.cpp
#   make hosts      cross-compile them (host.mk)
#   make sd         link libadf.a to the platform and package the SD card image, with the
#                   programs, data/ and full/: build/<design>/sd_card/sd_card.img
#
# On the board, as root, in the FAT partition of the card (mount /dev/mmcblk0p1 /mnt):
#   export XCL_EMULATION_MODE=hw
#   ./tput.exe dut.xclbin
#
# Needs Vitis 2024.2, the VCK190 base platform (PLATFORM_REPO_PATHS) and the Versal common
# image 2024.2 with its SDK installed (YOCTO_ARTIFACTS: the folder holding
# xilinx-versal-common-v2024.2/ and sdk/), in a shell that sources the SDK environment
# (sdk/environment-setup-*) first and Vitis after it.

SHELL       := /bin/bash
.SHELLFLAGS := -o pipefail -c

DESIGN      ?= $(error set DESIGN, e.g. DESIGN=C4-24/direct)
DESIGN_DIR  := $(abspath ../designs/$(DESIGN))
BUILD       := $(abspath build/$(DESIGN))
PLATFORM    ?= $(PLATFORM_REPO_PATHS)/xilinx_vck190_base_202420_1/xilinx_vck190_base_202420_1.xpfm
COMMON      ?= $(YOCTO_ARTIFACTS)/xilinx-versal-common-v2024.2
SYSROOT     ?= $(YOCTO_ARTIFACTS)/sdk/sysroots/cortexa72-cortexa53-xilinx-linux
FRAMES      ?= $(error set FRAMES)
FULL_FRAMES ?= $(error set FULL_FRAMES)
GEN_HOST    := python3 $(abspath ../generate/gen_host.py)
PROGS       := tput tput_full latency_cold latency_pipeline latency_warm

.PHONY: help frames host-src hosts sd clean
help:
	@sed -n '3,26p' Makefile

frames:
	cp $(FRAMES)/data_iq_board.txt $(DESIGN_DIR)/data/
	mkdir -p $(DESIGN_DIR)/full && cp $(FULL_FRAMES)/data_iq_board.txt $(DESIGN_DIR)/full/

host-src:
	cd $(DESIGN_DIR) && mkdir -p host && \
	$(GEN_HOST) --mode tput                         --out host/tput.cpp && \
	$(GEN_HOST) --mode tput --input full/data_iq_board.txt --out host/tput_full.cpp && \
	$(GEN_HOST) --mode latency                      --out host/latency_cold.cpp && \
	$(GEN_HOST) --mode latency --run-first          --out host/latency_pipeline.cpp && \
	$(GEN_HOST) --mode latency --warm               --out host/latency_warm.cpp

hosts:
	$(MAKE) -C $(DESIGN_DIR) -f $(abspath host.mk) SYSROOT=$(SYSROOT) PROGS="$(PROGS)"

$(BUILD)/dut.xsa: $(DESIGN_DIR)/libadf.a system.cfg
	mkdir -p $(BUILD)
	cd $(BUILD) && v++ --link --save-temps --target hw --platform $(PLATFORM) \
	    --config $(abspath system.cfg) $(DESIGN_DIR)/libadf.a --output dut.xsa 2>&1 | tee link.log

sd: $(BUILD)/dut.xsa $(foreach p,$(PROGS),$(DESIGN_DIR)/host/$(p).exe)
	rm -rf $(BUILD)/sd_card
	cd $(BUILD) && v++ --package --save-temps --target hw --platform $(PLATFORM) \
	    --package.out_dir $(BUILD)/sd_card --package.defer_aie_run \
	    --package.rootfs $(COMMON)/rootfs.ext4 --package.kernel_image $(COMMON)/Image \
	    --package.boot_mode=sd \
	    $(foreach p,$(PROGS),--package.sd_file $(DESIGN_DIR)/host/$(p).exe) \
	    --package.sd_dir $(DESIGN_DIR)/data --package.sd_dir $(DESIGN_DIR)/full \
	    dut.xsa $(DESIGN_DIR)/libadf.a -o dut.xclbin 2>&1 | tee package.log

clean:
	rm -rf build
