#!/bin/bash
# 20:12 PKT: resume of RT-DETR showed broken losses (giou 3.6 / cls 0.015 / l1 7.1 vs 0.50/0.51/0.25 before) -> fine-tune from epoch-1 weights instead, 11 more epochs.
cd /content
pkill -f "bash /content/after.sh"; pkill -f "name=rtdetr_l_ppe"; pkill -f "rtdetr_l_ppe/weights/last.pt"; sleep 15; pkill -9 -f "rtdetr_l_ppe"; sleep 5
cp -n /content/runs/rtdetr_l_ppe/weights/last.pt /content/rt_ep1.pt
cp /content/runs/rtdetr_l_ppe/results.csv /content/rt_ep1_results.csv
yolo detect train model=/content/rt_ep1.pt data=final.yaml epochs=11 imgsz=640 batch=16 seed=0 workers=6 project=/content/runs name=rtdetr_l_ppe exist_ok=True plots=True cache=ram close_mosaic=4 warmup_epochs=1 > train_rtdetr3.log 2>&1 &
RT=$!
while pgrep -f "name=yolo11s_ppe" >/dev/null; do sleep 30; done
wait $RT
mkdir -p mot && cp mot_gt.txt mot/gt.txt
bash repo/scripts/final_eval.sh > final_eval.log 2>&1
echo ALL_FINISHED >> final_eval.log
