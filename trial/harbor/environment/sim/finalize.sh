#!/bin/sh
set -eu

if [ ! -f /data/final.json ] && [ -f /run/assemblybench.pid ]; then
    kill -USR1 "$(cat /run/assemblybench.pid)" 2>/dev/null || true
fi

# Wait for the trusted writer to close the episode and video before collection.
remaining=2790
while [ ! -f /data/final.json ] || [ ! -f /data/capture_done ]; do
    if [ ! -f /run/assemblybench.pid ] || [ "$remaining" -le 0 ]; then
        echo 'Simulator did not finish collecting evidence. See /data/server.log.' >&2
        exit 1
    fi
    sleep 1
    remaining=$((remaining - 1))
done
