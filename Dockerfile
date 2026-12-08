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
RUN git clone -b ENVIssues https://github.com/Thuvarakan-Mahendran/Adaptive_AI_Fuzzer.git .
RUN rm -rf AFLplusplus \
 && git clone https://github.com/AFLplusplus/AFLplusplus.git AFLplusplus \
 && cd AFLplusplus && git checkout v4.08c && make source-only -j"$(nproc)"
RUN pip3 install --no-cache-dir numpy \
 && pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
ENV PATH="/research/AFLplusplus:${PATH}"
RUN make -C adaptive-fuzzer/ipc_bridge all \
 && make -C adaptive-fuzzer/c_mutator all \
 && make -C adaptive-fuzzer native
COPY lava_src/base64/coreutils-8.24-lava-safe  /research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe
COPY lava_src/md5sum/coreutils-8.24-lava-safe  /research/adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe
COPY lava_src/uniq/coreutils-8.24-lava-safe    /research/adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe
COPY lava_src/who/coreutils-8.24-lava-safe     /research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe
ENV gl_cv_func_fflush_stdin=yes
RUN for u in base64 md5sum uniq who; do \
      sed -i 's@^[[:space:]]*#error "Please port gnulib fseterr.*@  fp->_flags |= 0x0020; /* glibc _IO_ERR_SEEN */@' \
        /research/adaptive-fuzzer/targets/lava_m/$u/coreutils-8.24-lava-safe/lib/fseterr.c; \
    done
ENV AFL_LLVM_LAF_ALL=1
RUN make -C adaptive-fuzzer lava_base64 lava_md5sum lava_uniq
WORKDIR /research/adaptive-fuzzer
CMD ["bash"]
