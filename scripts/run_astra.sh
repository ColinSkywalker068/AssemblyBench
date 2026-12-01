#!/usr/bin/env bash
# Use an installed AssemblyBench environment and CPU offscreen rendering.
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export OPENBLAS_NUM_THREADS=1
python=${ASSEMBLYBENCH_PYTHON:-}
if [ -z "$python" ]; then
    for candidate in "$root/.venv/bin/python" /local_data/yz11445/envs/assemblybench/bin/python; do
        if [ -x "$candidate" ]; then
            python=$candidate
            break
        fi
    done
fi
exec "${python:-python3.12}" -m assemblybench.astra "$@"
