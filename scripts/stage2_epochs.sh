#!/bin/bash
# Stage 2 of the plan in docs/research-log.md, section 9.6: does a longer schedule (120 epochs instead of 80) still help?
# It is run on the design chosen by stage 1: with the high-resolution ConvNeXt branch if that branch gave at least
# +0.005 over the plain ViT-B at 80 epochs (B6: 0.7835), otherwise on the plain ViT-B.
cd "$(dirname "$0")/.."
v=$(grep -E "^EVAL ep 80 " logs/train_vitb_cnn_e80_f4.log 2>/dev/null | tail -1 | sed -E 's/.*val comp ([0-9.]+).*/\1/')
echo "stage 1 result (ViT-B + CNN branch, 80 epochs): ${v:-missing}; plain ViT-B, 80 epochs: 0.7835"
if [ -n "$v" ] && awk "BEGIN{exit !($v >= 0.7885)}"; then
    echo "CNN branch adopted -> 120 epochs with the branch"
    python code/train.py --name vitb_cnn_e120_f4 --backbone vit_base_patch16_dinov3.lvd1689m --cnn convnext_tiny.dinov3_lvd1689m --fold 4 --epochs 120 --eval-every 8 --grad-ckpt 2>&1 | tee logs/train_vitb_cnn_e120_f4.log
else
    echo "CNN branch not adopted -> 120 epochs on the plain ViT-B"
    python code/train.py --name vitb_e120_f4 --backbone vit_base_patch16_dinov3.lvd1689m --fold 4 --epochs 120 --eval-every 8 2>&1 | tee logs/train_vitb_e120_f4.log
fi
