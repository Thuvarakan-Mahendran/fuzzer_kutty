# =============================================================================
# Makefile – adaptive-fuzzer build system
#
# Manages two compilation tiers:
#   Tier A (native):  AFL++-instrumented binaries with AddressSanitizer
#   Tier B (cross):   Static ARM / RISC-V binaries for QEMU emulation
#
# Usage:
#   make native         – build both native fuzzer binaries
#   make arm            – cross-compile both ARM static binaries
#   make riscv          – cross-compile both RISC-V static binaries
#   make all            – build all tiers
#   make clean          – remove all build artefacts
#   make run_modbus     – quick single-input smoke test (Modbus, native)
#   make run_uart       – quick single-input smoke test (UART, native)
# =============================================================================

# -----------------------------------------------------------------------------
# Directories
# -----------------------------------------------------------------------------

BUILD_NATIVE   := build/native
BUILD_ARM      := build/arm
BUILD_RISCV    := build/riscv

MODBUS_SRCS    := targets/modbus/modbus_rtu.c targets/modbus/modbus_server.c targets/modbus/harness_modbus.c
UART_SRCS      := targets/uart/uart_async_rx.c targets/uart/harness_uart.c
CMUX_SRCS      := targets/cmux/modem_cmux.c targets/cmux/modem_pipe.c \
                  targets/cmux/zephyr_compat.c targets/cmux/harness_cmux.c

MODBUS_HDRS    := targets/modbus/include/zephyr_compat.h
UART_HDRS      := targets/uart/include/zephyr_compat.h
CMUX_HDRS      := targets/cmux/include/zephyr_compat.h targets/cmux/include/modem_cmux.h build/.cmux_flags

MODBUS_INC     := -Itargets/modbus/include
UART_INC       := -Itargets/uart/include
CMUX_INC       := -Itargets/cmux/include
# CMUX variant flags (see targets/cmux/README.md):
#   default         NULL frame.data fault fixed (upstream-style), FCS bypassed;
#                   used for all campaigns (the trivial fault would dominate them)
#   CMUX_FLAGS=     original v3.7.0 behaviour, NULL frame.data fault present
#   CMUX_FLAGS='-DCMUX_PATCH_FCS_DATA_PTR=1 -DCMUX_FCS_BYPASS=0'  also enforce FCS
CMUX_FLAGS     ?= -DCMUX_PATCH_FCS_DATA_PTR=1
# Record the flags in a stamp file so that changing CMUX_FLAGS forces a rebuild
# (otherwise make would keep a binary built with different flags).
CMUX_STAMP     := build/.cmux_flags
$(shell mkdir -p build; echo '$(CMUX_FLAGS)' | cmp -s - $(CMUX_STAMP) || echo '$(CMUX_FLAGS)' > $(CMUX_STAMP))

# -----------------------------------------------------------------------------
# Tier A: Native compilation (Rule 1 & ENV-8 Sanitized vs Unsanitized)
#
#   Compiler : afl-clang-fast  (AFL++ coverage-tracking instrumentation)
#   Sanitizer: AddressSanitizer (-fsanitize=address) on *_native, disabled on
#              *_native_noasan for matched cross-architecture comparisons.
#   Opt level: -O2
# -----------------------------------------------------------------------------

AFL_WRAPPER := afl-clang-fast
REAL_CLANG  := /usr/lib/llvm-14/bin/clang
NATIVE_CFLAGS        := -O2 -fsanitize=address -g -Wall -Wextra \
                        -Wno-unused-parameter -Wno-unused-function
NATIVE_NOASAN_CFLAGS := -O2 -g -Wall -Wextra \
                        -Wno-unused-parameter -Wno-unused-function

MODBUS_NATIVE        := $(BUILD_NATIVE)/fuzzer_modbus_native
UART_NATIVE          := $(BUILD_NATIVE)/fuzzer_uart_native
MODBUS_NATIVE_NOASAN := $(BUILD_NATIVE)/fuzzer_modbus_native_noasan
UART_NATIVE_NOASAN   := $(BUILD_NATIVE)/fuzzer_uart_native_noasan
CMUX_NATIVE          := $(BUILD_NATIVE)/fuzzer_cmux_native
CMUX_NATIVE_NOASAN   := $(BUILD_NATIVE)/fuzzer_cmux_native_noasan

.PHONY: native native_modbus native_uart native_cmux native_noasan native_modbus_noasan native_uart_noasan native_cmux_noasan

native: native_modbus native_uart native_cmux native_noasan

native_noasan: native_modbus_noasan native_uart_noasan native_cmux_noasan

native_modbus: $(MODBUS_NATIVE)
$(MODBUS_NATIVE): $(MODBUS_SRCS) $(MODBUS_HDRS) | $(BUILD_NATIVE)
	AFL_CC=$(REAL_CLANG) $(AFL_WRAPPER) --afl-llvm $(NATIVE_CFLAGS) $(MODBUS_INC) $(MODBUS_SRCS) -o $@
	@echo "[Tier A / ASan] Built $@"

native_uart: $(UART_NATIVE)
$(UART_NATIVE): $(UART_SRCS) $(UART_HDRS) | $(BUILD_NATIVE)
	AFL_CC=$(REAL_CLANG) $(AFL_WRAPPER) --afl-llvm $(NATIVE_CFLAGS) $(UART_INC) $(UART_SRCS) -o $@
	@echo "[Tier A / ASan] Built $@"

native_cmux: $(CMUX_NATIVE)
$(CMUX_NATIVE): $(CMUX_SRCS) $(CMUX_HDRS) | $(BUILD_NATIVE)
	AFL_CC=$(REAL_CLANG) $(AFL_WRAPPER) --afl-llvm $(NATIVE_CFLAGS) $(CMUX_FLAGS) $(CMUX_INC) $(CMUX_SRCS) -o $@
	@echo "[Tier A / ASan] Built $@"

native_cmux_noasan: $(CMUX_NATIVE_NOASAN)
$(CMUX_NATIVE_NOASAN): $(CMUX_SRCS) $(CMUX_HDRS) | $(BUILD_NATIVE)
	AFL_CC=$(REAL_CLANG) $(AFL_WRAPPER) --afl-llvm $(NATIVE_NOASAN_CFLAGS) $(CMUX_FLAGS) $(CMUX_INC) $(CMUX_SRCS) -o $@
	@echo "[Tier A / NoASan] Built $@"

native_modbus_noasan: $(MODBUS_NATIVE_NOASAN)
$(MODBUS_NATIVE_NOASAN): $(MODBUS_SRCS) $(MODBUS_HDRS) | $(BUILD_NATIVE)
	AFL_CC=$(REAL_CLANG) $(AFL_WRAPPER) --afl-llvm $(NATIVE_NOASAN_CFLAGS) $(MODBUS_INC) $(MODBUS_SRCS) -o $@
	@echo "[Tier A / NoASan] Built $@"

native_uart_noasan: $(UART_NATIVE_NOASAN)
$(UART_NATIVE_NOASAN): $(UART_SRCS) $(UART_HDRS) | $(BUILD_NATIVE)
	AFL_CC=$(REAL_CLANG) $(AFL_WRAPPER) --afl-llvm $(NATIVE_NOASAN_CFLAGS) $(UART_INC) $(UART_SRCS) -o $@
	@echo "[Tier A / NoASan] Built $@"

# -----------------------------------------------------------------------------
# Tier B: Cross-architecture compilation (Rule 2)
#
#   ARM:    arm-linux-gnueabihf-gcc   → qemu-arm
#   RISC-V: riscv64-linux-gnu-gcc    → qemu-riscv64
#
#   Flag: -static  – bundles libc so binaries run inside baremetal QEMU
# -----------------------------------------------------------------------------

ARM_CC         := arm-linux-gnueabihf-gcc
RISCV_CC       := riscv64-linux-gnu-gcc
CROSS_CFLAGS   := -O2 -static -g -Wall -Wextra \
                  -Wno-unused-parameter -Wno-unused-function \
                  -fno-reorder-functions -fno-reorder-blocks-and-partition

# Target-only coverage under QEMU: the marker objects bracket the target code
# (see targets/common/fuzz_range_begin.c) and every cross build writes
# <binary>.coderange = "<start> <end>", read by scripts/run_campaign.sh.
RANGE_BEGIN    := targets/common/fuzz_range_begin.c
RANGE_END      := targets/common/fuzz_range_end.c
ARM_NM         := arm-linux-gnueabihf-nm
RISCV_NM       := riscv64-linux-gnu-nm
# $(call write_coderange,<nm>,<binary>)
write_coderange = $(1) $(2) | awk '$$3=="__fuzz_target_code_begin"{b=$$1} $$3=="__fuzz_target_code_end"{e=$$1} END{if(b==""||e==""){exit 1}; print "0x" b, "0x" e}' > $(2).coderange

MODBUS_ARM     := $(BUILD_ARM)/fuzzer_modbus_arm
UART_ARM       := $(BUILD_ARM)/fuzzer_uart_arm
CMUX_ARM       := $(BUILD_ARM)/fuzzer_cmux_arm

MODBUS_RISCV   := $(BUILD_RISCV)/fuzzer_modbus_riscv
UART_RISCV     := $(BUILD_RISCV)/fuzzer_uart_riscv
CMUX_RISCV     := $(BUILD_RISCV)/fuzzer_cmux_riscv

.PHONY: arm arm_modbus arm_uart arm_cmux riscv riscv_modbus riscv_uart riscv_cmux

arm: arm_modbus arm_uart arm_cmux

arm_modbus: $(MODBUS_ARM)
$(MODBUS_ARM): $(MODBUS_SRCS) $(MODBUS_HDRS) $(RANGE_BEGIN) $(RANGE_END) | $(BUILD_ARM)
	$(ARM_CC) $(CROSS_CFLAGS) $(MODBUS_INC) $(RANGE_BEGIN) $(MODBUS_SRCS) $(RANGE_END) -o $@
	$(call write_coderange,$(ARM_NM),$@)
	@echo "[Tier B / ARM] Built $@"

arm_uart: $(UART_ARM)
$(UART_ARM): $(UART_SRCS) $(UART_HDRS) $(RANGE_BEGIN) $(RANGE_END) | $(BUILD_ARM)
	$(ARM_CC) $(CROSS_CFLAGS) $(UART_INC) $(RANGE_BEGIN) $(UART_SRCS) $(RANGE_END) -o $@
	$(call write_coderange,$(ARM_NM),$@)
	@echo "[Tier B / ARM] Built $@"

arm_cmux: $(CMUX_ARM)
$(CMUX_ARM): $(CMUX_SRCS) $(CMUX_HDRS) $(RANGE_BEGIN) $(RANGE_END) | $(BUILD_ARM)
	$(ARM_CC) $(CROSS_CFLAGS) $(CMUX_FLAGS) $(CMUX_INC) $(RANGE_BEGIN) $(CMUX_SRCS) $(RANGE_END) -o $@
	$(call write_coderange,$(ARM_NM),$@)
	@echo "[Tier B / ARM] Built $@"

riscv: riscv_modbus riscv_uart riscv_cmux

riscv_modbus: $(MODBUS_RISCV)
$(MODBUS_RISCV): $(MODBUS_SRCS) $(MODBUS_HDRS) $(RANGE_BEGIN) $(RANGE_END) | $(BUILD_RISCV)
	$(RISCV_CC) $(CROSS_CFLAGS) $(MODBUS_INC) $(RANGE_BEGIN) $(MODBUS_SRCS) $(RANGE_END) -o $@
	$(call write_coderange,$(RISCV_NM),$@)
	@echo "[Tier B / RISC-V] Built $@"

riscv_uart: $(UART_RISCV)
$(UART_RISCV): $(UART_SRCS) $(UART_HDRS) $(RANGE_BEGIN) $(RANGE_END) | $(BUILD_RISCV)
	$(RISCV_CC) $(CROSS_CFLAGS) $(UART_INC) $(RANGE_BEGIN) $(UART_SRCS) $(RANGE_END) -o $@
	$(call write_coderange,$(RISCV_NM),$@)
	@echo "[Tier B / RISC-V] Built $@"

# -----------------------------------------------------------------------------
# all: build every tier
# -----------------------------------------------------------------------------

riscv_cmux: $(CMUX_RISCV)
$(CMUX_RISCV): $(CMUX_SRCS) $(CMUX_HDRS) $(RANGE_BEGIN) $(RANGE_END) | $(BUILD_RISCV)
	$(RISCV_CC) $(CROSS_CFLAGS) $(CMUX_FLAGS) $(CMUX_INC) $(RANGE_BEGIN) $(CMUX_SRCS) $(RANGE_END) -o $@
	$(call write_coderange,$(RISCV_NM),$@)
	@echo "[Tier B / RISC-V] Built $@"

# -----------------------------------------------------------------------------
# Upstream Zephyr v3.7.0 parsers on the shared shim (targets/zshim): the parser
# sources are unmodified copies; see each targets/<name>/README.md.
#   make zshim_targets         ARM + RISC-V builds of all of them
#   make arm_http native_http  one target, one tier
# -----------------------------------------------------------------------------

ZSHIM_INC     := -Itargets/zshim/include
ZSHIM_HDRS    := targets/zshim/include/zshim.h
ZSHIM_TARGETS :=

# $(call zshim_target,<name>,<sources>)
define zshim_target
ZSHIM_TARGETS += $(1)
$(1)_SRCS := $(2)
$(1)_DEPS := $(2) $$(ZSHIM_HDRS) $$(wildcard targets/$(1)/*.h targets/$(1)/include/*/*.h targets/$(1)/include/*/*/*.h targets/$(1)/include/*/*/*/*.h)
$(1)_INC  := $$(ZSHIM_INC) -Itargets/$(1)/include -Itargets/$(1)
.PHONY: native_$(1) native_$(1)_noasan arm_$(1) riscv_$(1)
native_$(1): $$(BUILD_NATIVE)/fuzzer_$(1)_native
$$(BUILD_NATIVE)/fuzzer_$(1)_native: $$($(1)_DEPS) | $$(BUILD_NATIVE)
	AFL_CC=$$(REAL_CLANG) $$(AFL_WRAPPER) --afl-llvm $$(NATIVE_CFLAGS) $$($(1)_INC) $$($(1)_SRCS) -o $$@
native_$(1)_noasan: $$(BUILD_NATIVE)/fuzzer_$(1)_native_noasan
$$(BUILD_NATIVE)/fuzzer_$(1)_native_noasan: $$($(1)_DEPS) | $$(BUILD_NATIVE)
	AFL_CC=$$(REAL_CLANG) $$(AFL_WRAPPER) --afl-llvm $$(NATIVE_NOASAN_CFLAGS) $$($(1)_INC) $$($(1)_SRCS) -o $$@
arm_$(1): $$(BUILD_ARM)/fuzzer_$(1)_arm
$$(BUILD_ARM)/fuzzer_$(1)_arm: $$($(1)_DEPS) $$(RANGE_BEGIN) $$(RANGE_END) | $$(BUILD_ARM)
	$$(ARM_CC) $$(CROSS_CFLAGS) $$($(1)_INC) $$(RANGE_BEGIN) $$($(1)_SRCS) $$(RANGE_END) -o $$@
	$$(call write_coderange,$$(ARM_NM),$$@)
riscv_$(1): $$(BUILD_RISCV)/fuzzer_$(1)_riscv
$$(BUILD_RISCV)/fuzzer_$(1)_riscv: $$($(1)_DEPS) $$(RANGE_BEGIN) $$(RANGE_END) | $$(BUILD_RISCV)
	$$(RISCV_CC) $$(CROSS_CFLAGS) $$($(1)_INC) $$(RANGE_BEGIN) $$($(1)_SRCS) $$(RANGE_END) -o $$@
	$$(call write_coderange,$$(RISCV_NM),$$@)
endef

$(eval $(call zshim_target,http,targets/http/http_parser.c targets/http/http_parser_url.c targets/http/harness_http.c))
$(eval $(call zshim_target,json,targets/json/json.c targets/json/harness_json.c))
$(eval $(call zshim_target,coap,targets/coap/coap.c targets/coap/coap_link_format.c targets/coap/harness_coap.c))
$(eval $(call zshim_target,dns,targets/dns/dns_pack.c targets/dns/harness_dns.c))

.PHONY: zshim_targets
zshim_targets: $(foreach t,$(ZSHIM_TARGETS),arm_$(t) riscv_$(t))

.PHONY: all
all: native arm riscv
	@echo "[all] All tiers built."

# -----------------------------------------------------------------------------
# Smoke tests (single-run with /dev/null as the corpus seed)
# -----------------------------------------------------------------------------

.PHONY: run_modbus run_uart run_cmux

run_modbus: $(MODBUS_NATIVE)
	@echo "[smoke] Running Modbus harness with empty input …"
	echo -n "" | $(MODBUS_NATIVE) && echo "PASS" || echo "FAIL (non-zero exit)"

run_uart: $(UART_NATIVE)
	@echo "[smoke] Running UART harness with empty input …"
	echo -n "" | $(UART_NATIVE) && echo "PASS" || echo "FAIL (non-zero exit)"

run_cmux: $(CMUX_NATIVE)
	@echo "[smoke] Replaying CMUX seeds …"
	@for f in corpus/cmux_seeds/*.bin; do $(CMUX_NATIVE) $$f || { echo "FAIL $$f"; exit 1; }; done; echo "PASS"

# -----------------------------------------------------------------------------
# Seed corpus helpers
# -----------------------------------------------------------------------------

.PHONY: seeds

seeds:
	# Minimal valid Modbus RTU frames as initial corpus seeds
	# Frame: addr=0x01 fc=0x03 start=0x0000 qty=0x0001 crc=0x840A (CRC bypassed)
	printf '\x01\x03\x00\x00\x00\x01\x84\x0A' > corpus/modbus_seeds/read_holding_reg.bin
	# Frame: addr=0x01 fc=0x06 reg=0x0001 val=0x0003 crc=0x9869 (CRC bypassed)
	printf '\x01\x06\x00\x01\x00\x03\x98\x69' > corpus/modbus_seeds/write_single_reg.bin
	# Minimal UART seed: 4 bytes of incrementing data
	printf '\x01\x02\x03\x04' > corpus/uart_seeds/simple_stream.bin
	python3 scripts/gen_cmux_seeds.py corpus/cmux_seeds
	@echo "[seeds] Initial corpus seeds created."

# -----------------------------------------------------------------------------
# Directory guards
# -----------------------------------------------------------------------------

$(BUILD_NATIVE) $(BUILD_ARM) $(BUILD_RISCV):
	mkdir -p $@

# -----------------------------------------------------------------------------
# Clean
# -----------------------------------------------------------------------------

.PHONY: clean
clean:
	rm -rf $(BUILD_NATIVE) $(BUILD_ARM) $(BUILD_RISCV)
	@echo "[clean] Build artefacts removed."

# =============================================================================
# LAVA-M Coreutils targets
#
# These are full Coreutils 8.24 source trees instrumented with AFL++.
# They CANNOT be built with a direct $(AFL_CC) $(SRCS) -o $@ rule because:
#   1. Each tree needs generated config headers (config.h, lib/config.h)
#      produced by ./configure; without them ~200 Gnulib source files fail.
#   2. libcoreutils.a and the Gnulib portability library (libgnu.a) are
#      intermediate archives linked into each utility; these must be built
#      by the recursive Autotools make, not hand-assembled.
#   3. Autotools-generated sources (version.c, etc.) do not exist before
#      make runs; the dependency graph is managed by the generated Makefiles.
#   4. The existing NATIVE_CFLAGS include -fsanitize=address which conflicts
#      with the Autotools configure self-test programs; LAVA-M builds pass
#      their own CFLAGS='-g -O2' through the sub-make.
#
# Design: each target delegates entirely to the Autotools sub-build, then
# copies the finished binary into $(BUILD_NATIVE) under the fuzzer_* name.
# Source trees live in targets/lava_m/<util>/coreutils-8.24-lava-safe/ and
# are copies of the originals; the upstream corpus is never modified.
# =============================================================================

# -----------------------------------------------------------------------------
# LAVA-M source and output paths
# -----------------------------------------------------------------------------

LAVA_BASE   := targets/lava_m
LAVA_JOBS   := $(shell nproc)

#LAVA_CC     := afl-clang-fast
#LAVA_CXX    := afl-clang-fast++
# -DSLOW_BUT_NO_HACKS=1: gnulib freadseek.c portability fix.
# glibc 2.35+ (Ubuntu 22.04+) removed _IO_ftrylockfile which gnulib used to
# detect GNU libc and select a fast file-pointer path.  Without this flag,
# freadseek.c emits a #error and the build fails.  SLOW_BUT_NO_HACKS forces
# the generic fseek-based path, which is fully correct for fuzzing purposes.
#LAVA_CFLAGS := -g -O2 -DSLOW_BUT_NO_HACKS=1
LAVA_WRAPPER := afl-clang-fast
LAVA_REAL_CC := /usr/lib/llvm-14/bin/clang
LAVA_REAL_CXX := /usr/lib/llvm-14/bin/clang++
LAVA_CFLAGS := -g -O2 -DSLOW_BUT_NO_HACKS=1 \
               -include $(CURDIR)/targets/lava_m/lava_compat.h
LAVA_WHO_CFLAGS := -g -O0 -DSLOW_BUT_NO_HACKS=1 \
                   -include $(CURDIR)/targets/lava_m/lava_compat.h

FUZZER_BASE64 := $(BUILD_NATIVE)/fuzzer_base64
FUZZER_MD5SUM := $(BUILD_NATIVE)/fuzzer_md5sum
FUZZER_UNIQ   := $(BUILD_NATIVE)/fuzzer_uniq
FUZZER_WHO    := $(BUILD_NATIVE)/fuzzer_who

# Corpus directories
CORPUS_BASE64 := corpus/lava_base64
CORPUS_MD5SUM := corpus/lava_md5sum
CORPUS_UNIQ   := corpus/lava_uniq
CORPUS_WHO    := corpus/lava_who

.PHONY: lava lava_base64 lava_md5sum lava_uniq lava_who clean_lava smoke_lava

# Build all four LAVA-M utilities
lava: lava_base64 lava_md5sum lava_uniq lava_who
	@echo "[LAVA-M] All four targets staged under $(BUILD_NATIVE)."

LAVA_SHARED_DEPS := targets/lava_m/lava_compat.h \
                    targets/lava_m/lava_bug_hook.h \
                    ipc_bridge/common/lava_bug_shm.h

# ---- base64 -----------------------------------------------------------------
lava_base64: $(FUZZER_BASE64)

$(FUZZER_BASE64): $(LAVA_BASE)/base64/coreutils-8.24-lava-safe/src/base64.c $(LAVA_SHARED_DEPS) | $(BUILD_NATIVE) $(CORPUS_BASE64)
	@if ! grep -q "afl-clang-fast" $(LAVA_BASE)/base64/coreutils-8.24-lava-safe/Makefile 2>/dev/null; then \
	  echo "[LAVA-M] Configuring base64 ..."; \
	  cd $(LAVA_BASE)/base64/coreutils-8.24-lava-safe && \
	    FORCE_UNSAFE_CONFIGURE=1 \
	    CC='env AFL_CC=$(LAVA_REAL_CC) $(LAVA_WRAPPER) --afl-llvm' \
	    CXX='env AFL_CC=$(LAVA_REAL_CXX) $(LAVA_WRAPPER) --afl-llvm' \
	    CFLAGS='$(LAVA_CFLAGS)' \
	    ./configure --prefix="$$(pwd)/install" --disable-nls --disable-man; \
	fi
	@echo "[LAVA-M] Building base64 ..."
	$(MAKE) -C $(LAVA_BASE)/base64/coreutils-8.24-lava-safe -j$(LAVA_JOBS) \
	  AUTOMAKE=true ACLOCAL=true MAKEINFO=true HELP2MAN=true \
	  man1_MANS= \
	  EXTRA_MANS=
	@test -f $(LAVA_BASE)/base64/coreutils-8.24-lava-safe/src/base64 || \
	  (echo "[LAVA-M] ERROR: src/base64 not found after build" && exit 1)
	cp $(LAVA_BASE)/base64/coreutils-8.24-lava-safe/src/base64 $@
	@echo "[LAVA-M] Staged $@"

# ---- md5sum -----------------------------------------------------------------
lava_md5sum: $(FUZZER_MD5SUM)

$(FUZZER_MD5SUM): $(LAVA_BASE)/md5sum/coreutils-8.24-lava-safe/src/md5sum.c $(LAVA_SHARED_DEPS) | $(BUILD_NATIVE) $(CORPUS_MD5SUM)
	@if ! grep -q "afl-clang-fast" $(LAVA_BASE)/md5sum/coreutils-8.24-lava-safe/Makefile 2>/dev/null; then \
	  echo "[LAVA-M] Configuring md5sum ..."; \
	  cd $(LAVA_BASE)/md5sum/coreutils-8.24-lava-safe && \
	    FORCE_UNSAFE_CONFIGURE=1 \
	    CC='env AFL_CC=$(LAVA_REAL_CC) $(LAVA_WRAPPER) --afl-llvm' \
	    CXX='env AFL_CC=$(LAVA_REAL_CXX) $(LAVA_WRAPPER) --afl-llvm' \
	    CFLAGS='$(LAVA_CFLAGS)' \
	    ./configure --prefix="$$(pwd)/install" --disable-nls --disable-man; \
	fi
	@echo "[LAVA-M] Building md5sum ..."
	$(MAKE) -C $(LAVA_BASE)/md5sum/coreutils-8.24-lava-safe -j$(LAVA_JOBS) \
          AUTOMAKE=true ACLOCAL=true MAKEINFO=true HELP2MAN=true \
          man1_MANS= \
          EXTRA_MANS=
	@test -f $(LAVA_BASE)/md5sum/coreutils-8.24-lava-safe/src/md5sum || \
	  (echo "[LAVA-M] ERROR: src/md5sum not found after build" && exit 1)
	cp $(LAVA_BASE)/md5sum/coreutils-8.24-lava-safe/src/md5sum $@
	@echo "[LAVA-M] Staged $@"

# ---- uniq -------------------------------------------------------------------
lava_uniq: $(FUZZER_UNIQ)

$(FUZZER_UNIQ): $(LAVA_BASE)/uniq/coreutils-8.24-lava-safe/src/uniq.c $(LAVA_SHARED_DEPS) | $(BUILD_NATIVE) $(CORPUS_UNIQ)
	@if ! grep -q "afl-clang-fast" $(LAVA_BASE)/uniq/coreutils-8.24-lava-safe/Makefile 2>/dev/null; then \
	  echo "[LAVA-M] Configuring uniq ..."; \
	  cd $(LAVA_BASE)/uniq/coreutils-8.24-lava-safe && \
	    FORCE_UNSAFE_CONFIGURE=1 \
	    CC='env AFL_CC=$(LAVA_REAL_CC) $(LAVA_WRAPPER) --afl-llvm' \
	    CXX='env AFL_CC=$(LAVA_REAL_CXX) $(LAVA_WRAPPER) --afl-llvm' \
	    CFLAGS='$(LAVA_CFLAGS)' \
	    ./configure --prefix="$$(pwd)/install" --disable-nls --disable-man; \
	fi
	@echo "[LAVA-M] Building uniq ..."
	$(MAKE) -C $(LAVA_BASE)/uniq/coreutils-8.24-lava-safe -j$(LAVA_JOBS) \
          AUTOMAKE=true ACLOCAL=true MAKEINFO=true HELP2MAN=true \
          man1_MANS= \
          EXTRA_MANS=
	@test -f $(LAVA_BASE)/uniq/coreutils-8.24-lava-safe/src/uniq || \
	  (echo "[LAVA-M] ERROR: src/uniq not found after build" && exit 1)
	cp $(LAVA_BASE)/uniq/coreutils-8.24-lava-safe/src/uniq $@
	@echo "[LAVA-M] Staged $@"

# ---- who --------------------------------------------------------------------
lava_who: $(FUZZER_WHO)

$(FUZZER_WHO): $(LAVA_BASE)/who/coreutils-8.24-lava-safe/src/who.c $(LAVA_SHARED_DEPS) | $(BUILD_NATIVE) $(CORPUS_WHO)
	@if ! grep -q "afl-clang-fast" $(LAVA_BASE)/who/coreutils-8.24-lava-safe/Makefile 2>/dev/null; then \
	  echo "[LAVA-M] Configuring who ..."; \
	  cd $(LAVA_BASE)/who/coreutils-8.24-lava-safe && \
	    FORCE_UNSAFE_CONFIGURE=1 \
	    CC='env AFL_CC=$(LAVA_REAL_CC) $(LAVA_WRAPPER) --afl-llvm' \
	    CXX='env AFL_CC=$(LAVA_REAL_CXX) $(LAVA_WRAPPER) --afl-llvm' \
	    CFLAGS='$(LAVA_CFLAGS)' \
	    ./configure --prefix="$$(pwd)/install" --disable-nls --disable-man; \
	fi
	@echo "[LAVA-M] Building who ..."
	$(MAKE) -C $(LAVA_BASE)/who/coreutils-8.24-lava-safe -j$(LAVA_JOBS) \
          AUTOMAKE=true ACLOCAL=true MAKEINFO=true HELP2MAN=true \
          CFLAGS='$(LAVA_WHO_CFLAGS)' \
          man1_MANS= \
          EXTRA_MANS= \
          lib/libcoreutils.a src/who
	@test -f $(LAVA_BASE)/who/coreutils-8.24-lava-safe/src/who || \
	  (echo "[LAVA-M] ERROR: src/who not found after build" && exit 1)
	cp $(LAVA_BASE)/who/coreutils-8.24-lava-safe/src/who $@
	@echo "[LAVA-M] Staged $@"

# -----------------------------------------------------------------------------
# clean_lava – remove staged LAVA-M binaries only
# Does NOT delete source copies or the upstream corpus.
# -----------------------------------------------------------------------------

clean_lava:
	rm -f $(FUZZER_BASE64) $(FUZZER_MD5SUM) $(FUZZER_UNIQ) $(FUZZER_WHO)
	@echo "[LAVA-M] Staged binaries removed. Source trees preserved."

# -----------------------------------------------------------------------------
# smoke_lava – functional smoke tests for all four staged binaries
# Verifies staged binaries exist before running any test.
# -----------------------------------------------------------------------------

smoke_lava: $(FUZZER_BASE64) $(FUZZER_MD5SUM) $(FUZZER_UNIQ) $(FUZZER_WHO)
	@echo "[smoke_lava] Verifying staged binaries ..."
	@test -x $(FUZZER_BASE64) || (echo "MISSING: $(FUZZER_BASE64)" && exit 1)
	@test -x $(FUZZER_MD5SUM) || (echo "MISSING: $(FUZZER_MD5SUM)" && exit 1)
	@test -x $(FUZZER_UNIQ)   || (echo "MISSING: $(FUZZER_UNIQ)"   && exit 1)
	@test -x $(FUZZER_WHO)    || (echo "MISSING: $(FUZZER_WHO)"     && exit 1)
	@echo "--- base64 smoke test ---"
	$(FUZZER_BASE64) -d $(CORPUS_BASE64)/seed.txt > /dev/null
	@echo "--- md5sum smoke test ---"
	$(FUZZER_MD5SUM) -c $(CORPUS_MD5SUM)/seed.txt > /dev/null 2>&1 || true
	@echo "--- uniq smoke test ---"
	$(FUZZER_UNIQ) $(CORPUS_UNIQ)/seed.txt > /dev/null
	@echo "--- who smoke test ---"
	$(FUZZER_WHO) $(CORPUS_WHO)/utmp.clean > /dev/null 2>&1 || true
	@echo "[smoke_lava] All smoke tests completed."

# -----------------------------------------------------------------------------
# sync_lava_seeds – sync canonical seeds from upstream LAVA-M distribution
# -----------------------------------------------------------------------------

.PHONY: sync_lava_seeds
sync_lava_seeds: | $(CORPUS_BASE64) $(CORPUS_MD5SUM) $(CORPUS_UNIQ) $(CORPUS_WHO)
	@echo "[sync_lava_seeds] Syncing official LAVA-M canonical seeds ..."
	cp $(CURDIR)/../lava_corpus/LAVA-M/base64/fuzzer_input/rand.b64 $(CORPUS_BASE64)/seed.txt
	cp $(CURDIR)/../lava_corpus/LAVA-M/md5sum/fuzzer_input/giantpanda-bin-md5s $(CORPUS_MD5SUM)/seed.txt
	rm -f $(CORPUS_MD5SUM)/test.txt
	cp $(CURDIR)/../lava_corpus/LAVA-M/uniq/fuzzer_input/TODO $(CORPUS_UNIQ)/seed.txt
	cp $(CURDIR)/../lava_corpus/LAVA-M/who/inputs/utmp $(CORPUS_WHO)/utmp.clean
	@echo "[sync_lava_seeds] Canonical seeds synced."

# -----------------------------------------------------------------------------
# Corpus directory guards for LAVA-M
# -----------------------------------------------------------------------------

$(CORPUS_BASE64) $(CORPUS_MD5SUM) $(CORPUS_UNIQ) $(CORPUS_WHO):
	mkdir -p $@
