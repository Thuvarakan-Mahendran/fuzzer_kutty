#!/usr/bin/env bash
# =============================================================================
# run_campaign.sh – Unified Orchestrator for Native & Baseline Fuzzing Campaigns
#
# Supports:
#   - Modes:    adaptive (default), random (18-op uniform baseline), stock_afl
#   - Targets:  base64, md5sum, uniq, who, modbus, uart, cmux
#   - ENV-2:    Schema v3 (198-D state, 18 operators)
#   - ENV-3:    MAP_SHARED LAVA bug SHM, crash_only vs generalized_fault rewards
#   - ENV-4:    Local instrumented AFLplusplus + manifest.json + evaluate_campaign.py
#   - ENV-8:    ASan abort_on_error=1 default + --sanitizer none (noasan embedded)
#   - ENV-9:    Strict setup_host.sh --check unless --dev-allow-host-bypasses
#   - ENV-10:   Per-target MUTATOR_MAX_SIZE_BYTES + matching afl-fuzz -G
#
# Usage:
#   ./scripts/run_campaign.sh [options] [<target> [duration_sec] [out_dir]]
#
# Options:
#   --target TARGET                    base64|md5sum|uniq|who|modbus|uart|cmux|http|json|coap|dns
#   --duration SECONDS                 Campaign timeout for afl-fuzz -V (default: 43200)
#   --out-dir PATH                     Campaign output directory
#   --mode MODE                        adaptive|bandit|random|stock_afl (default: adaptive).
#                                      bandit = adaptive with the PPO daemon replaced by the
#                                      Thompson-sampling scheduler (ppo_scheduler/bandit_daemon.py);
#                                      BANDIT_EXTRA_ARGS passes e.g. "--gamma 0.999 --prior f.json"
#   --baseline MODE                    Alias for --mode
#   --reward-mode MODE                 crash_only|generalized_fault (default: crash_only)
#   --sanitizer SAN                    asan|none (default: asan; 'none' selects _noasan for modbus/uart)
#   --max-size BYTES                   Override MUTATOR_MAX_SIZE_BYTES and afl-fuzz -G
#   --python PATH                      Python interpreter (default: python3)
#   --dev-allow-host-bypasses          Opt-in bypass for core_pattern/cpufreq/affinity (logged in manifest)
#   --no-eval                          Skip post-campaign evaluate_campaign.py
#   --arch ARCH                        native|arm|riscv (default: native). arm/riscv run the static
#                                      cross binary under AFL++ QEMU mode (-Q) and are only valid for
#                                      modbus/uart/cmux. Coverage scope: see --coverage-scope.
#   --no-triage                        Skip post-campaign GDB crash triage (arm/riscv only)
#   --exec-budget N                    Stop after ~N target executions (afl-fuzz -E); --duration
#                                      remains a safety cap
#   --corpus DIR                       Override the target's default seed corpus
#   --reward-shaping none|dense        Dense partial-progress reward (meta-learning extension;
#                                      default none = base-paper reward)
#   --reward-cov log|linear            Coverage term of the reward: log2(1+new edges) (default)
#                                      or the base paper's linear count
#   --coverage-scope target|all        arm/riscv only. target (default): AFL++ instruments only
#                                      the target code bracketed in <binary>.coderange (as
#                                      native compiler instrumentation does); all: every executed
#                                      edge incl. the statically linked libc (Experiment 1/2)
#
# Environment:
#   PPO_LOAD_CHECKPOINT                Checkpoint for the PPO daemon (--load-checkpoint)
#   FUZZ_SHAPING_W_HITCOUNT/_LOCAL     Dense shaping weights (default 0.25 / 0.50, as in
#                                      Experiment 2)
#   PPO_EXTRA_DAEMON_ARGS              Extra ppo_daemon.py arguments (space-separated), e.g.
#                                      "--mask-coverage --reset-normalizer --fresh-optimizer"
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESEARCH_DIR="$(dirname "$PROJECT_DIR")"

TARGET="base64"
DURATION="43200"
OUT_DIR=""
MODE="adaptive"
REWARD_MODE=""
SANITIZER="asan"
MAX_SIZE_OVERRIDE=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEV_ALLOW_HOST_BYPASSES="${DEV_ALLOW_HOST_BYPASSES:-0}"
RUN_EVAL=1
ARCH="native"
RUN_TRIAGE=1
EXEC_BUDGET=""
REWARD_SHAPING="none"
REWARD_COV="log"
COVERAGE_SCOPE_REQ="target"
CORPUS_OVERRIDE=""

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="${2:?Missing value for --target}"
            shift 2
            ;;
        --duration)
            DURATION="${2:?Missing value for --duration}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="${2:?Missing value for --out-dir}"
            shift 2
            ;;
        --mode|--baseline)
            MODE="${2:?Missing value for $1}"
            shift 2
            ;;
        --reward-mode)
            REWARD_MODE="${2:?Missing value for --reward-mode}"
            shift 2
            ;;
        --sanitizer)
            SANITIZER="${2:?Missing value for --sanitizer}"
            shift 2
            ;;
        --max-size)
            MAX_SIZE_OVERRIDE="${2:?Missing value for --max-size}"
            shift 2
            ;;
        --python)
            PYTHON_BIN="${2:?Missing value for --python}"
            shift 2
            ;;
        --dev-allow-host-bypasses)
            DEV_ALLOW_HOST_BYPASSES=1
            shift
            ;;
        --no-eval)
            RUN_EVAL=0
            shift
            ;;
        --arch)
            ARCH="${2:?Missing value for --arch}"
            shift 2
            ;;
        --no-triage)
            RUN_TRIAGE=0
            shift
            ;;
        --exec-budget)
            EXEC_BUDGET="${2:?Missing value for --exec-budget}"
            shift 2
            ;;
        --reward-shaping)
            REWARD_SHAPING="${2:?Missing value for --reward-shaping}"
            shift 2
            ;;
        --reward-cov)
            REWARD_COV="${2:?Missing value for --reward-cov}"
            shift 2
            ;;
        --coverage-scope)
            COVERAGE_SCOPE_REQ="${2:?Missing value for --coverage-scope}"
            shift 2
            ;;
        --corpus)
            CORPUS_OVERRIDE="${2:?Missing value for --corpus}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,35p' "$0"
            exit 0
            ;;
        --*)
            echo "[ERROR] Unknown option: $1" >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ ${#POSITIONAL[@]} -ge 1 ]]; then
    TARGET="${POSITIONAL[0]}"
fi
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then
    DURATION="${POSITIONAL[1]}"
fi
if [[ ${#POSITIONAL[@]} -ge 3 ]]; then
    OUT_DIR="${POSITIONAL[2]}"
fi

case "$MODE" in
    adaptive|bandit|random|stock_afl) ;;
    *)
        echo "[ERROR] Invalid --mode '$MODE' (expected: adaptive, bandit, random, stock_afl)" >&2
        exit 2
        ;;
esac

case "$REWARD_SHAPING" in
    none|dense) ;;
    *)
        echo "[ERROR] Invalid --reward-shaping '$REWARD_SHAPING' (expected: none, dense)" >&2
        exit 2
        ;;
esac
if [[ -n "$EXEC_BUDGET" && ! "$EXEC_BUDGET" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] --exec-budget must be a positive integer (got '$EXEC_BUDGET')" >&2
    exit 2
fi

case "$SANITIZER" in
    asan|none) ;;
    *)
        echo "[ERROR] Invalid --sanitizer '$SANITIZER' (expected: asan, none)" >&2
        exit 2
        ;;
esac

case "$ARCH" in
    native|arm|riscv) ;;
    *)
        echo "[ERROR] Invalid --arch '$ARCH' (expected: native, arm, riscv)" >&2
        exit 2
        ;;
esac
if [[ "$ARCH" != "native" ]]; then
    case "$TARGET" in
        modbus|uart|cmux|http|json|coap|dns) ;;
        *)
            echo "[ERROR] --arch $ARCH is only supported for modbus/uart/cmux/http/json/coap/dns (got target '$TARGET')" >&2
            exit 2
            ;;
    esac
    # Cross binaries are plain (uninstrumented, unsanitized) static ELFs; QEMU adds coverage.
    SANITIZER="none"
fi

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
if [[ -z "$OUT_DIR" ]]; then
    if [[ "$ARCH" == "native" ]]; then
        OUT_DIR="${PROJECT_DIR}/fuzzing_out/campaign_${TARGET}_${MODE}_${RUN_ID}"
    else
        OUT_DIR="${PROJECT_DIR}/fuzzing_out/campaign_${TARGET}_${ARCH}_${MODE}_${RUN_ID}"
    fi
fi
CKPT_DIR="${OUT_DIR}/checkpoints"
METRICS_DIR="${OUT_DIR}/metrics"

AI_SOCK="/tmp/afl_ai_bridge_${RUN_ID}.sock"
DL_SOCK="/tmp/afl_dl_bridge_${RUN_ID}.sock"
LAVA_SHM_FILE="/dev/shm/lava_bug_${TARGET}_${RUN_ID}.shm"
# Per-campaign DL trace directory: parallel campaigns must not share or wipe it.
export AFL_DL_TRACE_DIR="/dev/shm/afl_dl_traces_${RUN_ID}"

IS_LAVA=0
case "$TARGET" in
    base64)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_base64"
        CORPUS="${PROJECT_DIR}/corpus/lava_base64"
        EXTRA_ARGS="-d @@"
        DEFAULT_MAX_SIZE=1048576
        IS_LAVA=1
        ;;
    md5sum)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_md5sum"
        CORPUS="${PROJECT_DIR}/corpus/lava_md5sum"
        EXTRA_ARGS="-c @@"
        DEFAULT_MAX_SIZE=1048576
        IS_LAVA=1
        ;;
    uniq)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_uniq"
        CORPUS="${PROJECT_DIR}/corpus/lava_uniq"
        EXTRA_ARGS="@@"
        DEFAULT_MAX_SIZE=1048576
        IS_LAVA=1
        ;;
    who)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_who"
        CORPUS="${PROJECT_DIR}/corpus/lava_who"
        EXTRA_ARGS="@@"
        DEFAULT_MAX_SIZE=1048576
        IS_LAVA=1
        ;;
    modbus)
        if [[ "$SANITIZER" == "none" ]]; then
            BINARY="${PROJECT_DIR}/build/native/fuzzer_modbus_native_noasan"
        else
            BINARY="${PROJECT_DIR}/build/native/fuzzer_modbus_native"
        fi
        CORPUS="${PROJECT_DIR}/corpus/modbus_seeds"
        EXTRA_ARGS="@@"
        DEFAULT_MAX_SIZE=256
        ;;
    uart)
        if [[ "$SANITIZER" == "none" ]]; then
            BINARY="${PROJECT_DIR}/build/native/fuzzer_uart_native_noasan"
        else
            BINARY="${PROJECT_DIR}/build/native/fuzzer_uart_native"
        fi
        CORPUS="${PROJECT_DIR}/corpus/uart_seeds"
        EXTRA_ARGS="@@"
        DEFAULT_MAX_SIZE=640
        ;;
    cmux)
        # Zephyr v3.7.0 modem CMUX (held-out generalisation target, see targets/cmux/)
        if [[ "$SANITIZER" == "none" ]]; then
            BINARY="${PROJECT_DIR}/build/native/fuzzer_cmux_native_noasan"
        else
            BINARY="${PROJECT_DIR}/build/native/fuzzer_cmux_native"
        fi
        CORPUS="${PROJECT_DIR}/corpus/cmux_seeds"
        EXTRA_ARGS="@@"
        DEFAULT_MAX_SIZE=1026   # 2 header bytes + 1024-byte modem stream
        ;;
    http|json|coap|dns)
        # Upstream Zephyr v3.7.0 parsers on the shared shim (see targets/<name>/README.md)
        if [[ "$SANITIZER" == "none" ]]; then
            BINARY="${PROJECT_DIR}/build/native/fuzzer_${TARGET}_native_noasan"
        else
            BINARY="${PROJECT_DIR}/build/native/fuzzer_${TARGET}_native"
        fi
        CORPUS="${PROJECT_DIR}/corpus/small_seeds/${TARGET}"
        EXTRA_ARGS="@@"
        case "$TARGET" in
            http) DEFAULT_MAX_SIZE=2050 ;;   # 2 header bytes + 2048-byte stream
            *)    DEFAULT_MAX_SIZE=1024 ;;
        esac
        ;;
    *)
        echo "[ERROR] Unknown target '$TARGET' (supported: base64, md5sum, uniq, who, modbus, uart, cmux, http, json, coap, dns)" >&2
        exit 1
        ;;
esac

MAX_SIZE_BYTES="${MAX_SIZE_OVERRIDE:-$DEFAULT_MAX_SIZE}"
if [[ -n "$CORPUS_OVERRIDE" ]]; then
    if [[ ! -d "$CORPUS_OVERRIDE" ]]; then
        echo "[ERROR] --corpus directory not found: $CORPUS_OVERRIDE" >&2
        exit 2
    fi
    CORPUS="$(cd "$CORPUS_OVERRIDE" && pwd)"
fi

# Cross-architecture (QEMU user-mode emulation via AFL++ -Q)
QEMU_FLAG=""
QEMU_DIR=""
EMULATION="native"
COVERAGE_SCOPE="instrumented_edges"
if [[ "$ARCH" != "native" ]]; then
    BINARY="${PROJECT_DIR}/build/${ARCH}/fuzzer_${TARGET}_${ARCH}"
    QEMU_DIR="${PROJECT_DIR}/build/qemu_${ARCH}_bin"
    QEMU_FLAG="-Q"
    EMULATION="qemu-user"
    # By default QEMU counts every edge executed in the binary (incl. the statically
    # linked libc); total_edges in fuzzer_stats is only the 65536-slot map size.
    # With --coverage-scope target (default) only the target's own code is
    # instrumented, using the address range written by the Makefile.
    case "$COVERAGE_SCOPE_REQ" in
        target)
            if [[ ! -f "${BINARY}.coderange" ]]; then
                echo "[ERROR] ${BINARY}.coderange missing: rebuild with 'make ${ARCH}' or use --coverage-scope all" >&2
                exit 1
            fi
            read -r CODE_START CODE_END < "${BINARY}.coderange"
            export AFL_CODE_START="$CODE_START" AFL_CODE_END="$CODE_END"
            COVERAGE_SCOPE="target_code_only:${CODE_START}-${CODE_END}"
            ;;
        all)
            unset AFL_CODE_START AFL_CODE_END || true
            COVERAGE_SCOPE="all_code_incl_libc"
            ;;
        *)
            echo "[ERROR] Invalid --coverage-scope '$COVERAGE_SCOPE_REQ' (expected: target, all)" >&2
            exit 1
            ;;
    esac
    if [[ ! -x "${QEMU_DIR}/afl-qemu-trace" ]]; then
        echo "[ERROR] QEMU tracer missing: ${QEMU_DIR}/afl-qemu-trace" >&2
        exit 1
    fi
    if ! "${QEMU_DIR}/afl-qemu-trace" -version >/dev/null 2>&1; then
        echo "[ERROR] ${QEMU_DIR}/afl-qemu-trace does not start (missing libglib2.0-0?). Try: ldd ${QEMU_DIR}/afl-qemu-trace" >&2
        exit 1
    fi
fi

# Auto-default REWARD_MODE when not explicitly provided on CLI:
# LAVA-M adaptive/random runs default to 'generalized_fault' so non-crashing
# validated LAVA bug activations receive +10.0 RL/DL credit out of the box.
if [[ -z "$REWARD_MODE" ]]; then
    if [[ "$IS_LAVA" == "1" && "$MODE" != "stock_afl" ]]; then
        REWARD_MODE="generalized_fault"
    else
        REWARD_MODE="crash_only"
    fi
fi

case "$REWARD_MODE" in
    crash_only|generalized_fault) ;;
    *)
        echo "[ERROR] Invalid --reward-mode '$REWARD_MODE' (expected: crash_only, generalized_fault)" >&2
        exit 2
        ;;
esac

# Resolve instrumented local AFLplusplus binary (ENV-4)
AFL_FUZZ_BIN="${RESEARCH_DIR}/AFLplusplus/afl-fuzz"
if [[ ! -x "$AFL_FUZZ_BIN" ]]; then
    if command -v afl-fuzz >/dev/null 2>&1; then
        AFL_FUZZ_BIN="$(command -v afl-fuzz)"
        echo "[WARN] Local AFLplusplus/afl-fuzz missing; falling back to system $AFL_FUZZ_BIN (mutated counters may be 0)." >&2
    else
        echo "[ERROR] Neither ${RESEARCH_DIR}/AFLplusplus/afl-fuzz nor system afl-fuzz found." >&2
        exit 1
    fi
fi

# Pre-flight binary & corpus checks
if [[ ! -x "$BINARY" ]]; then
    echo "[ERROR] Target binary missing or not executable: $BINARY" >&2
    echo "Build targets first with: make -C ${PROJECT_DIR} all" >&2
    exit 1
fi

if [[ ! -d "$CORPUS" ]]; then
    echo "[ERROR] Seed corpus directory missing: $CORPUS" >&2
    exit 1
fi

# ENV-10 preflight check: no initial seed exceeds TARGET max_size
"$PYTHON_BIN" - <<'PY' "$CORPUS" "$MAX_SIZE_BYTES"
import os, sys
corpus_dir, limit = sys.argv[1], int(sys.argv[2])
oversized = []
for fn in sorted(os.listdir(corpus_dir)):
    p = os.path.join(corpus_dir, fn)
    if os.path.isfile(p) and os.path.getsize(p) > limit:
        oversized.append((fn, os.path.getsize(p)))
if oversized:
    raise SystemExit(f"[ERROR] Initial seeds exceed max_size={limit}: {oversized}")
PY

# ENV-9 Host configuration check
HOST_CHECK_JSON="$("${SCRIPT_DIR}/setup_host.sh" --check --json || true)"
HOST_READY="$("$PYTHON_BIN" -c 'import json,sys; print("1" if json.loads(sys.argv[1]).get("host_ready") else "0")' "$HOST_CHECK_JSON")"
if [[ "$HOST_READY" != "1" ]]; then
    if [[ "$DEV_ALLOW_HOST_BYPASSES" == "1" ]]; then
        echo "[WARN] Host check failed, continuing under --dev-allow-host-bypasses (non-formal dev mode)." >&2
        export AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1
        export AFL_SKIP_CPUFREQ=1
        export AFL_NO_AFFINITY=1
    else
        echo "[ERROR] Formal host check failed: $HOST_CHECK_JSON" >&2
        echo "Run: sudo bash ${SCRIPT_DIR}/setup_host.sh --apply" >&2
        echo "Or pass --dev-allow-host-bypasses for unprivileged smoke tests." >&2
        exit 1
    fi
else
    unset AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES AFL_SKIP_CPUFREQ AFL_NO_AFFINITY || true
fi

MUTATOR_SO="${PROJECT_DIR}/c_mutator/libmutator.so"
if [[ "$MODE" != "stock_afl" && ! -f "$MUTATOR_SO" ]]; then
    echo "[INFO] Compiling custom mutator library..."
    make -C "${PROJECT_DIR}/c_mutator" all
fi

echo "============================================================================="
echo " Campaign: ${TARGET^^} | Arch: ${ARCH} | Mode: ${MODE} | Reward: ${REWARD_MODE} | Sanitizer: ${SANITIZER}"
echo "============================================================================="
echo " AFL++ Binary    : $AFL_FUZZ_BIN"
echo " Target Binary   : $BINARY"
echo " Seed Corpus     : $CORPUS"
echo " Max Input Size  : ${MAX_SIZE_BYTES} bytes"
echo " Duration        : ${DURATION}s ($(( DURATION / 3600 ))h $(( (DURATION % 3600) / 60 ))m)"
echo " Output Directory: $OUT_DIR"
echo " Dev Host Bypass : $DEV_ALLOW_HOST_BYPASSES"
echo "============================================================================="

mkdir -p "$OUT_DIR" "$CKPT_DIR" "$METRICS_DIR" "${PROJECT_DIR}/logs"

# Clean stale IPC sockets & trace / SHM remnants before startup
rm -f "$AI_SOCK" "$DL_SOCK" "$LAVA_SHM_FILE"
rm -rf "$AFL_DL_TRACE_DIR"
mkdir -p "$AFL_DL_TRACE_DIR"

PPO_PID=""
DL_PID=""

cleanup() {
    echo ""
    echo "[SHUTDOWN] Cleaning up campaign resources..."
    if [[ -n "$PPO_PID" ]] && kill -0 "$PPO_PID" 2>/dev/null; then
        kill -TERM "$PPO_PID" 2>/dev/null || true
        wait "$PPO_PID" 2>/dev/null || true
        echo "  [OK] PPO daemon stopped."
    fi
    if [[ -n "$DL_PID" ]] && kill -0 "$DL_PID" 2>/dev/null; then
        kill -TERM "$DL_PID" 2>/dev/null || true
        wait "$DL_PID" 2>/dev/null || true
        echo "  [OK] DL daemon stopped."
    fi
    rm -f "$AI_SOCK" "$DL_SOCK" "$LAVA_SHM_FILE"
    rm -rf "$AFL_DL_TRACE_DIR"
    echo "[SHUTDOWN] Clean exit."
}
trap cleanup EXIT INT TERM

# Export mutator & sanitizer configuration
if [[ -n "$QEMU_DIR" ]]; then
    # afl-fuzz -Q looks for afl-qemu-trace in AFL_PATH: one directory per guest architecture.
    export AFL_PATH="$QEMU_DIR"
fi
export MUTATOR_MAX_SIZE_BYTES="$MAX_SIZE_BYTES"
export FUZZ_TARGET_NAME="$TARGET"
export FUZZ_REWARD_MODE="$REWARD_MODE"
export FUZZ_REWARD_SHAPING="$REWARD_SHAPING"
case "$REWARD_COV" in
    log|linear) export FUZZ_REWARD_COV="$REWARD_COV" ;;
    *) echo "[ERROR] Invalid --reward-cov '$REWARD_COV' (expected: log, linear)" >&2; exit 1 ;;
esac
export ASAN_OPTIONS="abort_on_error=1:symbolize=0:detect_leaks=0"
if [[ ! -t 1 ]]; then
    export AFL_NO_UI=1
fi

VALIDATED_BUGS_PATH=""
if [[ "$IS_LAVA" == "1" ]]; then
    VALIDATED_BUGS_PATH="${RESEARCH_DIR}/lava_corpus/LAVA-M/${TARGET}/validated_bugs"
    if [[ -f "$VALIDATED_BUGS_PATH" ]]; then
        export LAVA_VALIDATED_BUGS_FILE="$VALIDATED_BUGS_PATH"
    fi
    export LAVA_WITNESS_DIR="${OUT_DIR}/lava_bugs"
    export LAVA_BUG_EVENTS_PATH="${METRICS_DIR}/bug_events.jsonl"
    if [[ "$MODE" != "stock_afl" ]]; then
        export LAVA_BUG_SHM_PATH="$LAVA_SHM_FILE"
    else
        unset LAVA_BUG_SHM_PATH || true
    fi
else
    unset LAVA_VALIDATED_BUGS_FILE LAVA_WITNESS_DIR LAVA_BUG_EVENTS_PATH LAVA_BUG_SHM_PATH || true
fi

# Start daemons only in adaptive mode
if [[ "$MODE" == "adaptive" || "$MODE" == "bandit" ]]; then
    if ! "$PYTHON_BIN" -c "import numpy, torch" >/dev/null 2>&1; then
        echo "[ERROR] Python interpreter '$PYTHON_BIN' is missing required 'numpy' or 'torch' packages for adaptive mode." >&2
        exit 1
    fi

    export AI_BRIDGE_SOCK="$AI_SOCK"
    export DL_BRIDGE_SOCK="$DL_SOCK"
    # The PPO/DL networks are tiny: one CPU thread per daemon is fastest. PyTorch's
    # default (one thread per core) collapses when several campaigns run in
    # parallel (a 0.25 s PPO update took 715 s with 4 parallel campaigns).
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    unset MUTATOR_DISABLE_IPC || true

    PPO_EXTRA_ARGS=()
    if [[ -n "${PPO_LOAD_CHECKPOINT:-}" ]]; then
        PPO_EXTRA_ARGS+=(--load-checkpoint "$PPO_LOAD_CHECKPOINT")
    fi
    if [[ -n "${PPO_EXTRA_DAEMON_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        PPO_EXTRA_ARGS+=(${PPO_EXTRA_DAEMON_ARGS})
    fi

    if [[ "$MODE" == "bandit" ]]; then
        BANDIT_ARGS=()
        if [[ -n "${BANDIT_EXTRA_ARGS:-}" ]]; then
            # shellcheck disable=SC2206
            BANDIT_ARGS+=(${BANDIT_EXTRA_ARGS})
        fi
        echo "[1/4] Starting Thompson-sampling scheduler daemon..."
        "$PYTHON_BIN" "${RESEARCH_DIR}/ppo_scheduler/bandit_daemon.py" \
            --sock "$AI_SOCK" \
            --metrics-dir "${METRICS_DIR}" \
            "${BANDIT_ARGS[@]}" \
            > "${PROJECT_DIR}/logs/bandit_daemon_${TARGET}_${RUN_ID}.log" 2>&1 &
    else
        echo "[1/4] Starting PPO Mutation Scheduler daemon..."
        "$PYTHON_BIN" "${RESEARCH_DIR}/ppo_scheduler/ppo_daemon.py" \
            --sock "$AI_SOCK" \
            --reward-mode "$REWARD_MODE" \
            --save-checkpoint "${CKPT_DIR}/ppo_final.pt" \
            --metrics-dir "${METRICS_DIR}" \
            "${PPO_EXTRA_ARGS[@]}" \
            > "${PROJECT_DIR}/logs/ppo_daemon_${TARGET}_${RUN_ID}.log" 2>&1 &
    fi
    PPO_PID=$!

    echo "[2/4] Starting DL Seed Prioritization daemon..."
    "$PYTHON_BIN" "${RESEARCH_DIR}/dl_seed_optimizer/dl_daemon.py" \
        --sock "$DL_SOCK" \
        --reward-mode "$REWARD_MODE" \
        --checkpoint "${CKPT_DIR}/dl_final.pt" \
        > "${PROJECT_DIR}/logs/dl_daemon_${TARGET}_${RUN_ID}.log" 2>&1 &
    DL_PID=$!

    echo "[3/4] Waiting for IPC bridge sockets..."
    MAX_WAIT=40
    WAITED=0
    while [[ $WAITED -lt $MAX_WAIT ]]; do
        if [[ -S "$AI_SOCK" ]] && [[ -S "$DL_SOCK" ]]; then
            break
        fi
        sleep 0.5
        WAITED=$(( WAITED + 1 ))
    done
    if [[ ! -S "$AI_SOCK" ]] || [[ ! -S "$DL_SOCK" ]]; then
        echo "[ERROR] Daemons failed to bind sockets within $(( MAX_WAIT / 2 ))s." >&2
        exit 1
    fi
    echo "  [OK] ${MODE/adaptive/PPO} scheduler daemon connected on $AI_SOCK (PID: $PPO_PID)"
    echo "  [OK] DL daemon connected on $DL_SOCK (PID: $DL_PID)"

    export AFL_CUSTOM_MUTATOR_LIBRARY="$MUTATOR_SO"
    export AFL_CUSTOM_MUTATOR_ONLY=1
elif [[ "$MODE" == "random" ]]; then
    echo "[1/4] Mode 'random': disabling AI IPC; using 18-operator uniform random mutator."
    export AFL_CUSTOM_MUTATOR_LIBRARY="$MUTATOR_SO"
    export AFL_CUSTOM_MUTATOR_ONLY=1
    export MUTATOR_DISABLE_IPC=1
    unset AI_BRIDGE_SOCK DL_BRIDGE_SOCK || true
else
    echo "[1/4] Mode 'stock_afl': disabling custom mutator & AI daemons."
    unset AFL_CUSTOM_MUTATOR_LIBRARY AFL_CUSTOM_MUTATOR_ONLY MUTATOR_DISABLE_IPC AI_BRIDGE_SOCK DL_BRIDGE_SOCK || true
fi

# Record campaign provenance manifest BEFORE fuzzing
"$PYTHON_BIN" - <<'PY' \
    "${OUT_DIR}/manifest.json" "$RUN_ID" "$TARGET" "$MODE" "$REWARD_MODE" "$SANITIZER" \
    "$DURATION" "$AFL_FUZZ_BIN" "$BINARY" "$CORPUS" "$MAX_SIZE_BYTES" \
    "$DEV_ALLOW_HOST_BYPASSES" "$HOST_CHECK_JSON" "$VALIDATED_BUGS_PATH" \
    "$ARCH" "$EMULATION" "$COVERAGE_SCOPE" "$REWARD_SHAPING" "${EXEC_BUDGET:-0}" \
    "${PPO_LOAD_CHECKPOINT:-}" "${PPO_EXTRA_DAEMON_ARGS:-}" "$REWARD_COV" \
    "${DL_MIN_GRAD_STEPS:-200}" "${PPO_OBS_CLIP:-5.0}" \
    "${FUZZ_SHAPING_W_HITCOUNT:-0.25}" "${FUZZ_SHAPING_W_LOCAL:-0.50}"
import json, sys, time
(
    path, run_id, target, mode, rmode, san, dur, afl_bin, tgt_bin, corpus,
    max_sz, dev_bypass, host_json, val_bugs, arch, emulation, cov_scope,
    shaping, exec_budget, ppo_ckpt, ppo_extra, reward_cov, dl_min_steps, obs_clip,
    w_hit, w_local
) = sys.argv[1:]
manifest = {
    "run_id": run_id,
    "started_at_epoch": time.time(),
    "target": target,
    "mode": mode,
    "reward_mode": rmode,
    "sanitizer": san,
    "arch": arch,
    "emulation": emulation,
    "coverage_scope": cov_scope,
    "reward_shaping": shaping,
    "reward_cov": reward_cov,
    "shaping_weights": {"hitcount": float(w_hit), "local": float(w_local)} if shaping == "dense" else None,
    "dl_min_grad_steps_for_energy": int(dl_min_steps),
    "ppo_obs_clip": float(obs_clip),
    "exec_budget": int(exec_budget) or None,
    "ppo_load_checkpoint": ppo_ckpt or None,
    "ppo_extra_daemon_args": ppo_extra or None,
    "duration_sec": int(dur),
    "state_schema_version": 3,
    "action_dim": 18,
    "state_dim": 198,
    "max_size_bytes": int(max_sz),
    "afl_fuzz_bin": afl_bin,
    "binary": tgt_bin,
    "corpus": corpus,
    "validated_bugs_file": val_bugs or None,
    "dev_allow_host_bypasses": bool(int(dev_bypass)),
    "host_check": json.loads(host_json) if host_json else {},
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
PY

echo "[4/4] Launching AFL++ campaign..."
BUDGET_FLAG=""
if [[ -n "$EXEC_BUDGET" ]]; then
    BUDGET_FLAG="-E $EXEC_BUDGET"
fi
echo "Command: $AFL_FUZZ_BIN $QEMU_FLAG -i '$CORPUS' -o '$OUT_DIR' -G '$MAX_SIZE_BYTES' -V '$DURATION' $BUDGET_FLAG -- '$BINARY' $EXTRA_ARGS"
echo "-----------------------------------------------------------------------------"

set +e
# shellcheck disable=SC2086
# shellcheck disable=SC2086
"$AFL_FUZZ_BIN" $QEMU_FLAG -i "$CORPUS" -o "$OUT_DIR" -G "$MAX_SIZE_BYTES" -V "$DURATION" $BUDGET_FLAG -- "$BINARY" $EXTRA_ARGS
AFL_EXIT_CODE=$?
set -e

if [[ "$ARCH" != "native" && "$RUN_TRIAGE" == "1" ]]; then
    echo "[TRIAGE] Replaying saved crashes under qemu-user + GDB..."
    "$PYTHON_BIN" "${SCRIPT_DIR}/triage_crashes.py" \
        --out-dir "$OUT_DIR" \
        --binary "$BINARY" \
        --arch "$ARCH" || echo "[WARN] triage_crashes.py reported an error." >&2
fi

if [[ "$RUN_EVAL" == "1" ]]; then
    echo "[EVAL] Running post-campaign evaluation..."
    "$PYTHON_BIN" "${SCRIPT_DIR}/evaluate_campaign.py" \
        --out-dir "$OUT_DIR" \
        --target "$TARGET" \
        --binary "$BINARY" || echo "[WARN] evaluate_campaign.py reported an error." >&2
fi

echo "============================================================================="
echo " Campaign Completed: ${TARGET^^} (mode=${MODE}, afl_rc=${AFL_EXIT_CODE})"
echo " Results stored in: $OUT_DIR"
echo "============================================================================="
exit "$AFL_EXIT_CODE"
