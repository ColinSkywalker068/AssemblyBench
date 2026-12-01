#!/usr/bin/env bash
# Import three curated patterns from the official Breaking Bad everyday ZIP.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 /path/to/everyday_compressed.zip /path/to/output-directory" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
archive=$1
output=$2
python=${ASSEMBLYBENCH_PYTHON:-"$root/.venv/bin/python"}
prefix=everyday_compressed/Mug/b88bcf33f25c6cb15b4f129f868dedb
patterns=(fractured_65 fractured_57 mode_6)

test -f "$archive"
for pattern in "${patterns[@]}"; do
    if [ -e "$output/mug_$pattern" ]; then
        echo "Output already exists: $output/mug_$pattern" >&2
        exit 1
    fi
done

for pattern in "${patterns[@]}"; do
    "$python" -m assemblybench.cli convert "$archive" "$output/mug_$pattern" \
        --prefix "$prefix/$pattern"
done
