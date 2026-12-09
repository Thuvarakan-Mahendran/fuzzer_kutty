#!/usr/bin/env bash
# Start the adaptive-fuzzer container with campaign outputs and daemon logs
# stored on the host under ./adaptive-fuzzer/ (they survive container removal).
#
#   ./docker_run.sh                       # interactive shell in the container
#   ./docker_run.sh <command...>          # run a command, e.g.
#   ./docker_run.sh ./scripts/run_all_campaigns.sh --dev-allow-host-bypasses
#
# Host paths (relative to this script's directory):
#   adaptive-fuzzer/fuzzing_out   campaign outputs (queue, crashes, plot_data,
#                                 evaluation/, metrics/, checkpoints/, report/)
#   adaptive-fuzzer/logs          ppo_daemon_*.log / dl_daemon_*.log
#
# Files written by the container are owned by root on the host
# (fix with: sudo chown -R "$USER": adaptive-fuzzer/fuzzing_out adaptive-fuzzer/logs).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-adaptive-fuzzer}"

mkdir -p "${HERE}/adaptive-fuzzer/fuzzing_out" "${HERE}/adaptive-fuzzer/logs"

exec docker run -it --rm \
    --name "${CONTAINER_NAME:-afz}" \
    -v "${HERE}/adaptive-fuzzer/fuzzing_out:/research/adaptive-fuzzer/fuzzing_out" \
    -v "${HERE}/adaptive-fuzzer/logs:/research/adaptive-fuzzer/logs" \
    "${IMAGE}" "$@"
