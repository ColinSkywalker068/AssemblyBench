#!/bin/sh
set -eu

mkdir -p /data
python -u -m assemblybench.trial.server /srv/bundle --seed 7 --host 0.0.0.0 --port 8000 --output /data >> /data/server.log 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" > /run/assemblybench.pid
trap 'kill -TERM "$server_pid" 2>/dev/null || true' TERM INT

status=0
wait "$server_pid" || status=$?
rm -f /run/assemblybench.pid
printf '[sim] service exited (%s)\n' "$status" >> /data/server.log
# Harbor's collect hook and artifact copy run after the simulator may have exited.
exec sleep infinity
