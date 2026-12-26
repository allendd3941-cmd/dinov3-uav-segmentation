#!/bin/bash
# Short dry runs (40 iterations each, on an otherwise idle GPU) of the settings queued in runs/queue.txt, so that a
# crash or an out-of-memory error shows up now and not hours later in the middle of the queue.
# Prints one line per setting: OK / FAILED and the peak GPU memory.
cd "$(dirname "$0")/.."
B="--backbone vit_base_patch16_dinov3.lvd1689m --fold -1 --epochs 1 --max-iters 40 --name tmp_smoke"
run() {
    local tag="$1"; shift
    ( peak=0; while true; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$m" -gt "$peak" ] && peak=$m && echo "$peak" > /tmp/smoke_peak; sleep 1; done ) &
    local mon=$!
    echo 0 > /tmp/smoke_peak
    python code/train.py $B "$@" > logs/smoke_$tag.log 2>&1
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    if grep -q "^done in" logs/smoke_$tag.log; then s=OK; else s="FAILED: $(grep -E 'Error' logs/smoke_$tag.log | tail -1 | cut -c1-120)"; fi
    echo "SMOKE $tag: $s | peak GPU memory $(cat /tmp/smoke_peak) MiB | $(grep -E '^done in' logs/smoke_$tag.log)"
    rm -rf runs/tmp_smoke fig/tmp_smoke_curves.png
}
run plain_b8
run subset800 --subset 800
run dihedral --vflip --rot90
run spw3 --speckle-weight 3
run refine6 --refine 6
run cnn2_b8 --cnn convnext_tiny.dinov3_lvd1689m --grad-ckpt
run cnn3l1_b4 --cnn convnext_tiny.dinov3_lvd1689m --cnn-scale 3 --cnn-level 1 --batch 4 --grad-ckpt
run cnn4l1_b4 --cnn convnext_tiny.dinov3_lvd1689m --cnn-scale 4 --cnn-level 1 --batch 4 --grad-ckpt
run cnn3l1_b8 --cnn convnext_tiny.dinov3_lvd1689m --cnn-scale 3 --cnn-level 1 --batch 8 --grad-ckpt
echo "SMOKE finished"
