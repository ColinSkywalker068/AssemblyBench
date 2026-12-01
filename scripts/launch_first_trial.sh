#!/usr/bin/env bash
# Launch the staged job using EFE's native Harbor Codex agent.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 /path/to/staged/job.json" >&2
    exit 2
fi

job=$(realpath "$1")
trial_dir=$(dirname "$(dirname "$job")")
harbor_cli="${ASSEMBLYBENCH_HARBOR:-/local_data/yz11445/envs/assemblybench-harbor/bin/harbor}"
if [ -z "${CODEX_AUTH_JSON_PATH:-}" ]; then
    export CODEX_AUTH_JSON_PATH="${CODEX_HOME:?Set CODEX_HOME or CODEX_AUTH_JSON_PATH for the existing subscription login}/auth.json"
fi
test -r "$CODEX_AUTH_JSON_PATH"
export CODEX_AUTH_JSON_PATH="$(realpath -- "$CODEX_AUTH_JSON_PATH")"
export CUDA_VISIBLE_DEVICES=
cd "$trial_dir"
exec "$harbor_cli" run -c "$job" --cpus limit --memory limit -y
