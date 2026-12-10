# =============================================================================
# Adaptive AI Fuzzer – build environment
#
# BUILD (from the repository root; the LAVA-M source trees are COPY'd from the
# local build context because git only stores them as empty submodule pointers):
#   docker build -t adaptive-fuzzer .
#
# RUN (keeps campaign outputs + daemon logs on the host under ./adaptive-fuzzer/):
#   ./docker_run.sh            # see that script; it bind-mounts
#                              #   ./adaptive-fuzzer/fuzzing_out -> campaign output
#                              #   ./adaptive-fuzzer/logs        -> PPO/DL daemon logs
#
# NOTE: the repo is cloned from GitHub (REPO_URL / REPO_BRANCH), so only
# *pushed* commits are in the image. Docker caches the clone layer; after
# pushing new commits rebuild with:  docker build --no-cache -t adaptive-fuzzer .
# (or bump:  --build-arg CACHEBUST=$(date +%s)).
# =============================================================================
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git make cmake wget ca-certificates \
        clang-14 llvm-14 llvm-14-dev clang-tools-14 lld-14 \
        python3 python3-pip python3-dev \
        automake libtool libtool-bin bison flex gcc-multilib \
    && rm -rf /var/lib/apt/lists/*
RUN ln -sf /usr/bin/clang-14 /usr/local/bin/clang && \
    ln -sf /usr/bin/clang++-14 /usr/local/bin/clang++ && \
    ln -sf /usr/bin/llvm-config-14 /usr/local/bin/llvm-config

WORKDIR /research

ARG REPO_URL=https://github.com/Thuvarakan-Mahendran/fuzzer_kutty.git
ARG REPO_BRANCH=campaign
ARG CACHEBUST=0
RUN echo "cache-bust=${CACHEBUST}" \
 && git clone --depth 1 -b "${REPO_BRANCH}" "${REPO_URL}" . \
 # LAVA-1 is not used by any campaign (saves ~20 MB); LAVA-M (validated_bugs) is kept.
 && rm -rf lava_corpus/LAVA-1 \
 # The repo tracks prebuilt HOST binaries/objects. Remove them so everything is
 # rebuilt below against this image's toolchain and AFL++ (otherwise make may
 # consider them up to date and skip the build).
 && rm -rf adaptive-fuzzer/build/native \
 && rm -f adaptive-fuzzer/c_mutator/*.o adaptive-fuzzer/c_mutator/libmutator.so adaptive-fuzzer/c_mutator/test_agg \
 && rm -f adaptive-fuzzer/ipc_bridge/client_c/*.o adaptive-fuzzer/ipc_bridge/tests/test_ipc_client

RUN rm -rf AFLplusplus \
 && git clone https://github.com/AFLplusplus/AFLplusplus.git AFLplusplus \
 && cd AFLplusplus && git checkout v4.08c && make source-only -j"$(nproc)"

# Python deps: numpy + torch (CPU) for the PPO/DL daemons,
# matplotlib for plot_lava_coverage.py, pytest for the unit tests.
RUN pip3 install --no-cache-dir numpy matplotlib pytest \
 && pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

ENV PATH="/research/AFLplusplus:${PATH}"

RUN make -C adaptive-fuzzer/ipc_bridge all \
 && make -C adaptive-fuzzer/c_mutator all \
 && make -C adaptive-fuzzer native

# LAVA-M source trees: stored in git only as empty submodule pointers, so they are
# copied from the local build context (lava_corpus/LAVA-M/<t>/coreutils-8.24-lava-safe)
# into the location the Makefile builds in (adaptive-fuzzer/targets/lava_m/<t>/...).
COPY lava_corpus/LAVA-M/base64/coreutils-8.24-lava-safe  /research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe
COPY lava_corpus/LAVA-M/md5sum/coreutils-8.24-lava-safe  /research/adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe
COPY lava_corpus/LAVA-M/uniq/coreutils-8.24-lava-safe    /research/adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe
COPY lava_corpus/LAVA-M/who/coreutils-8.24-lava-safe     /research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe

ENV gl_cv_func_fflush_stdin=yes
# Build runs as root: coreutils' configure refuses that unless this is set. The Makefile
# only passes it to the first ./configure; make's automatic `config.status --recheck`
# re-runs configure without it, so it must be in the environment for the whole build.
ENV FORCE_UNSAFE_CONFIGURE=1
RUN for u in base64 md5sum uniq who; do \
      sed -i 's@^[[:space:]]*#error "Please port gnulib fseterr.*@  fp->_flags |= 0x0020; /* glibc _IO_ERR_SEEN */@' \
        /research/adaptive-fuzzer/targets/lava_m/$u/coreutils-8.24-lava-safe/lib/fseterr.c; \
    done

# Extra build deps for the copied coreutils trees (they carry config from the host build):
#  - gperf: file mtimes make gnulib's generated lib/iconv_open-*.h look stale, so make
#    regenerates them with gperf.
#  - libselinux1-dev: the host-generated config has SELinux enabled (-lselinux,
#    selinux/context.h needed by lib/se-context.c).
RUN apt-get update && apt-get install -y --no-install-recommends gperf libselinux1-dev \
    && rm -rf /var/lib/apt/lists/*

ENV AFL_LLVM_LAF_ALL=1
RUN make -C adaptive-fuzzer lava_base64 lava_md5sum lava_uniq lava_who \
 && test -x adaptive-fuzzer/build/native/fuzzer_who

# Embedded targets (modbus/uart) under QEMU emulation (ARM / RISC-V). Kept as a late
# layer so the expensive layers above stay cached.
#  - libglib2.0-0: runtime dependency of the prebuilt afl-qemu-trace emulators
#    (build/qemu_{arm,riscv}_bin/afl-qemu-trace); they do not start without it.
#  - qemu-user + gdb-multiarch: crash triage (scripts/triage_crashes.py) replays each
#    saved crash under qemu-user with a GDB stub to find where it faults.
#  - binutils (readelf/nm) normally comes with build-essential; listed for clarity.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 qemu-user gdb-multiarch binutils \
    && rm -rf /var/lib/apt/lists/* \
    && ( ldd adaptive-fuzzer/build/qemu_arm_bin/afl-qemu-trace adaptive-fuzzer/build/qemu_riscv_bin/afl-qemu-trace \
         | grep "not found" && exit 1 || true ) \
    && qemu-arm --version | head -1 && qemu-riscv64 --version | head -1 \
    && gdb-multiarch --version | head -1

# Output locations (bind-mount these from the host, see docker_run.sh)
RUN mkdir -p /research/adaptive-fuzzer/fuzzing_out /research/adaptive-fuzzer/logs

WORKDIR /research/adaptive-fuzzer
CMD ["bash"]
