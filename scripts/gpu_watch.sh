#!/bin/bash
# Watchdog for the GPU queue: returns, so that the caller can react, as soon as
#   - a queued job ends (a new END line in runs/queue_done.txt),
#   - the GPU has been idle (< 10% utilisation) for 4 minutes,
#   - the queue runner (tmux session gpuq) is gone, or
#   - the time limit (seconds, first argument; default 6 h) is reached.
cd "$(dirname "$0")/.."
limit=${1:-21600}; t0=$(date +%s); n0=$(grep -c " END " runs/queue_done.txt); idle=0
while true; do
    sleep 30
    n=$(grep -c " END " runs/queue_done.txt)
    if [ "$n" -gt "$n0" ]; then echo "WATCH job ended:"; tail -n $((n - n0 + 1)) runs/queue_done.txt | cut -c1-160; break; fi
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ "$u" -lt 10 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ "$idle" -ge 8 ]; then echo "WATCH GPU idle for 4 minutes"; break; fi
    if ! tmux has-session -t gpuq 2>/dev/null; then echo "WATCH queue runner (tmux gpuq) is not running"; break; fi
    if [ $(( $(date +%s) - t0 )) -ge "$limit" ]; then echo "WATCH time limit reached"; break; fi
done
date; echo "queue:"; awk '{print "  " NR, $4, $5}' runs/queue.txt; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
