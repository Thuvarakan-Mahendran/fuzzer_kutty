#!/usr/bin/env bash
# =============================================================================
# run_all_campaigns.sh – Run the full LAVA-M campaign matrix, then plot results.
#
# Runs run_campaign.sh sequentially for every (target, mode) pair:
#   targets: base64 md5sum uniq who          (LAVA-M only; modbus/uart excluded)
#   modes:   stock_afl random adaptive
# => 12 campaigns by default. Sequential on purpose: parallel runs would compete
#    for CPU and distort exec/s and coverage comparisons.
#
# After all campaigns finish it generates, under <root>/report/:
#   fig3_lava_coverage.{png,svg}        (plot_lava_coverage.py, Figure 3)
#   fig4_overlay_coverage.{png,svg}     (plot_lava_coverage.py, Figure 4)
#   <target>/evaluation_report.md + SVG charts   (plot_evaluation.py, per target)
#   <target>/fig5_ppo_policy_loss.png   (plot_metrics.py, adaptive runs only)
#   comparison_summary.{csv,json}       (evaluate_campaign.py --aggregate)
#
# Usage:
#   ./scripts/run_all_campaigns.sh [options]
#
# Options:
#   --duration SECONDS          Per-campaign duration (default: 3600)
#   --root DIR                  Output root (default: <project>/fuzzing_out/lava_matrix_<timestamp>)
#   --targets "a b ..."         Subset of: base64 md5sum uniq who
#   --modes "a b ..."           Subset of: stock_afl random adaptive
#   --python PATH               Python interpreter (default: python3)
#   --dev-allow-host-bypasses   Passed through to run_campaign.sh
#   --skip-existing             Skip a campaign whose <root>/<target>_<mode>/evaluation/campaign_summary.json exists
#   --report-only               Do not run campaigns; only (re)generate the report from existing ones
#   --dry-run                   Print what would run, run nothing
#   -h, --help                  Show this help
#
# A failed campaign is logged and the matrix continues; the exit code is 1 if any failed.
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESEARCH_DIR="$(dirname "$PROJECT_DIR")"

LAVA_TARGETS_ALL="base64 md5sum uniq who"
MODES_ALL="stock_afl random adaptive"

DURATION=3600
ROOT=""
TARGETS="$LAVA_TARGETS_ALL"
MODES="$MODES_ALL"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEV_BYPASS=0
SKIP_EXISTING=0
REPORT_ONLY=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --duration)  DURATION="${2:?Missing value for --duration}"; shift 2 ;;
        --root)      ROOT="${2:?Missing value for --root}"; shift 2 ;;
        --targets)   TARGETS="${2:?Missing value for --targets}"; shift 2 ;;
        --modes)     MODES="${2:?Missing value for --modes}"; shift 2 ;;
        --python)    PYTHON_BIN="${2:?Missing value for --python}"; shift 2 ;;
        --dev-allow-host-bypasses) DEV_BYPASS=1; shift ;;
        --skip-existing) SKIP_EXISTING=1; shift ;;
        --report-only)   REPORT_ONLY=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1" >&2; exit 2 ;;
    esac
done

# Validate targets (LAVA-M only) and modes
for t in $TARGETS; do
    case " $LAVA_TARGETS_ALL " in
        *" $t "*) ;;
        *) echo "[ERROR] Target '$t' not allowed (LAVA-M only: $LAVA_TARGETS_ALL)" >&2; exit 2 ;;
    esac
done
for m in $MODES; do
    case " $MODES_ALL " in
        *" $m "*) ;;
        *) echo "[ERROR] Mode '$m' invalid (expected: $MODES_ALL)" >&2; exit 2 ;;
    esac
done
if ! [[ "$DURATION" =~ ^[0-9]+$ ]] || [[ "$DURATION" -lt 1 ]]; then
    echo "[ERROR] --duration must be a positive integer (seconds)" >&2
    exit 2
fi

if [[ -z "$ROOT" ]]; then
    ROOT="${PROJECT_DIR}/fuzzing_out/lava_matrix_$(date +%Y%m%d_%H%M%S)"
fi
REPORT_DIR="${ROOT}/report"

read -r -a T_ARR <<< "$TARGETS"
read -r -a M_ARR <<< "$MODES"
TOTAL=$(( ${#T_ARR[@]} * ${#M_ARR[@]} ))

echo "============================================================================="
echo " LAVA-M campaign matrix"
echo "   targets  : $TARGETS"
echo "   modes    : $MODES"
echo "   duration : ${DURATION}s each  (${TOTAL} campaigns, ~$(( TOTAL * DURATION / 60 )) min total)"
echo "   root     : $ROOT"
echo "============================================================================="

FAILED=()
IDX=0

if [[ "$REPORT_ONLY" == "0" ]]; then
    for t in "${T_ARR[@]}"; do
        for m in "${M_ARR[@]}"; do
            IDX=$(( IDX + 1 ))
            OUT="${ROOT}/${t}_${m}"
            echo ""
            echo "[${IDX}/${TOTAL}] target=${t} mode=${m} -> ${OUT}"

            if [[ "$SKIP_EXISTING" == "1" && -f "${OUT}/evaluation/campaign_summary.json" ]]; then
                echo "  [SKIP] already evaluated."
                continue
            fi

            CMD=("${SCRIPT_DIR}/run_campaign.sh" --target "$t" --mode "$m"
                 --duration "$DURATION" --out-dir "$OUT" --python "$PYTHON_BIN")
            [[ "$DEV_BYPASS" == "1" ]] && CMD+=(--dev-allow-host-bypasses)

            if [[ "$DRY_RUN" == "1" ]]; then
                echo "  [DRY-RUN] ${CMD[*]}"
                continue
            fi

            mkdir -p "$ROOT"
            if ! "${CMD[@]}"; then
                echo "  [FAIL] ${t}/${m} (see output above)" >&2
                FAILED+=("${t}_${m}")
            fi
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
echo "[REPORT] Generating figures and tables in ${REPORT_DIR}"
mkdir -p "$REPORT_DIR"

# Only use campaigns that actually have an evaluation summary
ALL_DONE=()
declare -A PER_TARGET
for t in "${T_ARR[@]}"; do
    PER_TARGET[$t]=""
    for m in "${M_ARR[@]}"; do
        d="${ROOT}/${t}_${m}"
        if [[ -f "${d}/evaluation/campaign_summary.json" ]]; then
            ALL_DONE+=("$d")
            PER_TARGET[$t]+="$d "
        else
            echo "  [WARN] No evaluation for ${t}_${m}; omitted from report." >&2
        fi
    done
done

if [[ ${#ALL_DONE[@]} -eq 0 ]]; then
    echo "[REPORT] No evaluated campaigns found under ${ROOT}; nothing to plot." >&2
    exit 1
fi

"$PYTHON_BIN" "${SCRIPT_DIR}/evaluate_campaign.py" --aggregate "${ALL_DONE[@]}" \
    --agg-out-dir "$REPORT_DIR" || echo "  [WARN] aggregate failed" >&2

# Figures 3 & 4 (all targets)
"$PYTHON_BIN" "${SCRIPT_DIR}/plot_lava_coverage.py" --campaigns "${ALL_DONE[@]}" \
    --out-dir "$REPORT_DIR" || echo "  [WARN] plot_lava_coverage.py failed" >&2

# Per-target comparison charts/table and Figure 5 (PPO policy loss)
for t in "${T_ARR[@]}"; do
    read -r -a dirs <<< "${PER_TARGET[$t]}"
    [[ ${#dirs[@]} -eq 0 ]] && continue
    mkdir -p "${REPORT_DIR}/${t}"
    "$PYTHON_BIN" "${SCRIPT_DIR}/plot_evaluation.py" --campaigns "${dirs[@]}" \
        --out-dir "${REPORT_DIR}/${t}" || echo "  [WARN] plot_evaluation.py failed for ${t}" >&2

    csv="${ROOT}/${t}_adaptive/metrics/ppo_epoch_metrics.csv"
    if [[ -f "$csv" ]]; then
        "$PYTHON_BIN" "${RESEARCH_DIR}/ppo_scheduler/plot_metrics.py" --epoch-csv "$csv" \
            --output "${REPORT_DIR}/${t}/fig5_ppo_policy_loss.png" \
            || echo "  [WARN] plot_metrics.py failed for ${t}" >&2
    fi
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
