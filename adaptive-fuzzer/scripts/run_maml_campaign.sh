#!/usr/bin/env bash
# =============================================================================
# run_maml_campaign.sh – Full first-order MAML experiment in one command:
#   dense-reward check -> FOMAML meta-training -> joint-pretraining baseline ->
#   held-out evaluation on CMUX (arm, riscv) -> analysis report.
#
# Usage (inside the container, from /research/adaptive-fuzzer):
#   scripts/run_maml_campaign.sh <root> [extra run_maml_experiment.py options]
#
#   scripts/run_maml_campaign.sh fuzzing_out/maml_exp1
#   scripts/run_maml_campaign.sh fuzzing_out/maml_smoke --profile smoke
#   scripts/run_maml_campaign.sh fuzzing_out/maml_exp1 --jobs 3
#
# Re-running the same command resumes: finished episodes, iterations and
# evaluation runs are skipped. Output: <root>/report/report.md, <root>/experiment.log
# =============================================================================
set -euo pipefail

ROOT="${1:?usage: run_maml_campaign.sh <root> [options]}"
shift
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"
mkdir -p "$ROOT"

# Rebuild host-independent pieces if missing (the image already contains them).
[[ -f c_mutator/libmutator.so ]] || make -C c_mutator all

echo "[run_maml_campaign] $(date '+%F %T') root=$ROOT args=$*" | tee -a "$ROOT/experiment.log"
python3 -u "$SCRIPT_DIR/run_maml_experiment.py" --root "$ROOT" --dev-allow-host-bypasses "$@" \
    2>&1 | tee -a "$ROOT/experiment.log"
status=${PIPESTATUS[0]}
echo "[run_maml_campaign] $(date '+%F %T') exit=$status" | tee -a "$ROOT/experiment.log"
if [[ $status -eq 0 && -f "$ROOT/report/report.md" ]]; then
    echo "Report: $ROOT/report/report.md"
fi
exit "$status"
