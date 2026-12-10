#!/usr/bin/env bash
# =============================================================================
# run_all_embedded.sh – Embedded (Modbus/UART) campaign matrix under QEMU, then report.
#
# Runs run_campaign.sh sequentially for every (target, arch, mode):
#   targets: modbus uart  (cmux opt-in via --targets)
#   archs  : arm riscv                (AFL++ QEMU mode, -Q, user-mode emulation)
#   modes  : stock_afl adaptive       (AFL++ baseline vs our adaptive fuzzer)
# => 8 campaigns by default, 900 s each (~2 h of fuzzing, plus crash triage). Sequential on
#    purpose: parallel runs would compete for CPU and distort exec/s and coverage.
#
# After all campaigns finish it writes, under <root>/report/:
#   embedded_metrics_table.{md,csv,json}    AFL++ vs Adaptive per target/arch (+ gain %)
#   fig3_embedded_edges_over_time.{png,svg} edges found vs time, 2x2 (target x arch)
#   fig_embedded_metrics.{png,svg}          edges / distinct bugs / TTE / throughput bars
#   table3_bug_triage.md                    distinct bugs (signal, fault type, function)
#   fig5_ppo_policy_loss_<target>_<arch>.png PPO policy loss (adaptive campaigns)
#   comparison_summary.{csv,json}           flat per-campaign summary
#
# Usage:
#   ./scripts/run_all_embedded.sh [options]
#
# Options:
#   --duration SECONDS          Per-campaign duration (default: 900)
#   --root DIR                  Output root (default: <project>/fuzzing_out/embedded_<timestamp>)
#   --targets "a b"             Subset of: modbus uart cmux
#   --archs "a b"               Subset of: arm riscv
#   --modes "a b"               Subset of: stock_afl adaptive random   (default: stock_afl adaptive)
#   --python PATH               Python interpreter (default: python3)
#   --dev-allow-host-bypasses   Passed through to run_campaign.sh (needed inside Docker)
#   --no-triage                 Skip GDB crash triage (distinct bugs then unavailable)
#   --skip-existing             Skip campaigns that already have evaluation/campaign_summary.json
#   --report-only               Do not run campaigns; only (re)generate the report
#   --dry-run                   Print what would run, run nothing
#   -h, --help                  Show this help
#
# A failed campaign is logged and the matrix continues; exit code is 1 if any failed.
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESEARCH_DIR="$(dirname "$PROJECT_DIR")"

TARGETS_ALL="modbus uart cmux"
ARCHS_ALL="arm riscv"
MODES_ALL="stock_afl adaptive random"

DURATION=900
ROOT=""
TARGETS="modbus uart"   # cmux is opt-in: --targets "cmux"
ARCHS="$ARCHS_ALL"
MODES="stock_afl adaptive"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEV_BYPASS=0
NO_TRIAGE=0
SKIP_EXISTING=0
REPORT_ONLY=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --duration)  DURATION="${2:?Missing value for --duration}"; shift 2 ;;
        --root)      ROOT="${2:?Missing value for --root}"; shift 2 ;;
        --targets)   TARGETS="${2:?Missing value for --targets}"; shift 2 ;;
        --archs)     ARCHS="${2:?Missing value for --archs}"; shift 2 ;;
        --modes)     MODES="${2:?Missing value for --modes}"; shift 2 ;;
        --python)    PYTHON_BIN="${2:?Missing value for --python}"; shift 2 ;;
        --dev-allow-host-bypasses) DEV_BYPASS=1; shift ;;
        --no-triage)     NO_TRIAGE=1; shift ;;
        --skip-existing) SKIP_EXISTING=1; shift ;;
        --report-only)   REPORT_ONLY=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1" >&2; exit 2 ;;
    esac
done

check_subset() {  # name, allowed, given
    local name="$1" allowed="$2" given="$3" x
    for x in $given; do
        case " $allowed " in
            *" $x "*) ;;
            *) echo "[ERROR] $name '$x' invalid (allowed: $allowed)" >&2; exit 2 ;;
        esac
    done
}
check_subset "Target" "$TARGETS_ALL" "$TARGETS"
check_subset "Arch" "$ARCHS_ALL" "$ARCHS"
check_subset "Mode" "$MODES_ALL" "$MODES"
if ! [[ "$DURATION" =~ ^[0-9]+$ ]] || [[ "$DURATION" -lt 1 ]]; then
    echo "[ERROR] --duration must be a positive integer (seconds)" >&2
    exit 2
fi

if [[ -z "$ROOT" ]]; then
    ROOT="${PROJECT_DIR}/fuzzing_out/embedded_$(date +%Y%m%d_%H%M%S)"
fi
REPORT_DIR="${ROOT}/report"

read -r -a T_ARR <<< "$TARGETS"
read -r -a A_ARR <<< "$ARCHS"
read -r -a M_ARR <<< "$MODES"
TOTAL=$(( ${#T_ARR[@]} * ${#A_ARR[@]} * ${#M_ARR[@]} ))

echo "============================================================================="
echo " Embedded campaign matrix (QEMU user-mode)"
echo "   targets  : $TARGETS"
echo "   archs    : $ARCHS"
echo "   modes    : $MODES"
echo "   duration : ${DURATION}s each  (${TOTAL} campaigns, ~$(( TOTAL * DURATION / 60 )) min fuzzing + triage)"
echo "   root     : $ROOT"
echo "============================================================================="

FAILED=()
IDX=0

if [[ "$REPORT_ONLY" == "0" ]]; then
    for t in "${T_ARR[@]}"; do
        for a in "${A_ARR[@]}"; do
            for m in "${M_ARR[@]}"; do
                IDX=$(( IDX + 1 ))
                OUT="${ROOT}/${t}_${a}_${m}"
                echo ""
                echo "[${IDX}/${TOTAL}] target=${t} arch=${a} mode=${m} -> ${OUT}"

                if [[ "$SKIP_EXISTING" == "1" && -f "${OUT}/evaluation/campaign_summary.json" ]]; then
                    echo "  [SKIP] already evaluated."
                    continue
                fi

                CMD=("${SCRIPT_DIR}/run_campaign.sh" --target "$t" --arch "$a" --mode "$m"
                     --duration "$DURATION" --out-dir "$OUT" --python "$PYTHON_BIN")
                [[ "$DEV_BYPASS" == "1" ]] && CMD+=(--dev-allow-host-bypasses)
                [[ "$NO_TRIAGE" == "1" ]] && CMD+=(--no-triage)

                if [[ "$DRY_RUN" == "1" ]]; then
                    echo "  [DRY-RUN] ${CMD[*]}"
                    continue
                fi

                mkdir -p "$ROOT"
                if ! "${CMD[@]}"; then
                    echo "  [FAIL] ${t}/${a}/${m} (see output above)" >&2
                    FAILED+=("${t}_${a}_${m}")
                fi
            done
        done
    done
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo ""
    echo "[DRY-RUN] Report step would write to ${REPORT_DIR}"
    exit 0
fi

# ----------------------------- Report generation -----------------------------
echo ""
echo "[REPORT] Generating table and figures in ${REPORT_DIR}"
mkdir -p "$REPORT_DIR"

ALL_DONE=()
for t in "${T_ARR[@]}"; do
    for a in "${A_ARR[@]}"; do
        for m in "${M_ARR[@]}"; do
            d="${ROOT}/${t}_${a}_${m}"
            if [[ -f "${d}/evaluation/campaign_summary.json" ]]; then
                ALL_DONE+=("$d")
            else
                echo "  [WARN] No evaluation for ${t}_${a}_${m}; omitted from report." >&2
            fi
        done
    done
done

if [[ ${#ALL_DONE[@]} -eq 0 ]]; then
    echo "[REPORT] No evaluated campaigns found under ${ROOT}; nothing to plot." >&2
    exit 1
fi

"$PYTHON_BIN" "${SCRIPT_DIR}/evaluate_campaign.py" --aggregate "${ALL_DONE[@]}" \
    --agg-out-dir "$REPORT_DIR" || echo "  [WARN] aggregate failed" >&2

"$PYTHON_BIN" "${SCRIPT_DIR}/plot_embedded_report.py" --campaigns "${ALL_DONE[@]}" \
    --out-dir "$REPORT_DIR" || echo "  [WARN] plot_embedded_report.py failed" >&2

for t in "${T_ARR[@]}"; do
    for a in "${A_ARR[@]}"; do
        csv="${ROOT}/${t}_${a}_adaptive/metrics/ppo_epoch_metrics.csv"
        if [[ -f "$csv" ]]; then
            "$PYTHON_BIN" "${RESEARCH_DIR}/ppo_scheduler/plot_metrics.py" --epoch-csv "$csv" \
                --output "${REPORT_DIR}/fig5_ppo_policy_loss_${t}_${a}.png" \
                || echo "  [WARN] plot_metrics.py failed for ${t}/${a}" >&2
        fi
    done
done

echo ""
echo "============================================================================="
echo " Matrix complete. Report: ${REPORT_DIR}"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo " FAILED campaigns: ${FAILED[*]}"
    echo "============================================================================="
    exit 1
fi
echo "============================================================================="
