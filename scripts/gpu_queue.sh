#!/bin/bash
# Sequential GPU job runner: executes the lines of runs/queue.txt one at a time (first line first).
# Jobs can be appended or reordered while it runs.  Each line is a shell command; finished lines go to runs/queue_done.txt.
cd /workspace
Q=runs/queue.txt
while true; do
  if pgrep -f "code/train.py|code/infer.py" >/dev/null; then sleep 10; continue; fi
  line=$(head -n 1 "$Q" 2>/dev/null)
  if [ -z "$line" ]; then sleep 10; continue; fi
  sed -i '1d' "$Q"
  echo "$(date '+%F %T') START $line" >> runs/queue_done.txt
  bash -c "$line"
  echo "$(date '+%F %T') END   rc=$? $line" >> runs/queue_done.txt
done
