#!/bin/bash
# Short dry runs of DINOv3 ViT-H+/16 at batch 2 (the 12/06 test at batch 8 ran out of memory): does it fit in 32 GB,
# and how long does an iteration take?  Run on an otherwise idle GPU (as a line of runs/queue.txt).
# Prints one line per setting: OK / FAILED, peak GPU memory, seconds per iteration.
cd "$(dirname "$0")/.."
B="--backbone vit_huge_plus_patch16_dinov3.lvd1689m --fold -1 --epochs 1 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --name tmp_smoke_vith"
run() {
    local tag="$1"; shift
    ( peak=0; while true; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$m" -gt "$peak" ] && peak=$m && echo "$peak" > /tmp/smoke_peak; sleep 1; done ) &
    local mon=$!
    echo 0 > /tmp/smoke_peak
    python code/train.py $B "$@" 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > logs/smoke_$tag.log
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    if grep -q " done in" logs/smoke_$tag.log; then s=OK; else s="FAILED: $(grep -E 'Error' logs/smoke_$tag.log | tail -1 | cut -c1-120)"; fi
    # seconds per iteration between the first and the last progress line (printed every 100 iterations)
    spi=$(grep -E " it [0-9]+/" logs/smoke_$tag.log | awk 'NR==1{t0=$1; split($5,a,"/"); i0=a[1]} {t1=$1; split($5,a,"/"); i1=a[1]} END{if (i1>i0) printf "%.3f", (t1-t0)/(i1-i0); else printf "n/a"}')
    echo "SMOKE $tag: $s | peak GPU memory $(cat /tmp/smoke_peak) MiB | $spi s/iteration"
    rm -rf runs/tmp_smoke_vith fig/tmp_smoke_vith_curves.png
}
run vith_b2 --batch 2 --max-iters 300
run vith_b2_s15 --batch 2 --vit-scale 1.5 --max-iters 200
run vith_b1_s20 --batch 1 --vit-scale 2.0 --max-iters 200
echo "SMOKE finished"
