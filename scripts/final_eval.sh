#!/bin/bash
# Run after stage2_train.sh finishes, on an otherwise idle GPU (fps numbers depend on it).
set -x
cd /content/repo
cp /content/runs/yolo11s_ppe/weights/best.pt weights/yolo11s_ppe.pt
cp /content/runs/rtdetr_l_ppe/weights/best.pt weights/rtdetr_l_ppe.pt
cp /content/runs/stage1/weights/best.pt weights/yolo11s_stage1_public.pt
python scripts/evaluate.py --weights weights/yolo11s_stage1_public.pt weights/yolo11s_ppe.pt weights/rtdetr_l_ppe.pt \
  --data combined=/content/final.yaml public=/content/test_public.yaml local=/content/test_local.yaml --out results/metrics.json
python scripts/evaluate.py --weights weights/yolo11s_ppe.pt weights/rtdetr_l_ppe.pt --data local=/content/test_local.yaml --imgsz 960 --out results/metrics_local960.json
python scripts/mot_run.py weights/yolo11s_ppe.pt /content/bf21.webm results/mot_pred_yolo.txt
python scripts/mot_eval.py /content/mot/gt.txt results/mot_pred_yolo.txt results/mot_metrics_yolo.json
python scripts/mot_run.py weights/rtdetr_l_ppe.pt /content/bf21.webm results/mot_pred_rtdetr.txt
python scripts/mot_eval.py /content/mot/gt.txt results/mot_pred_rtdetr.txt results/mot_metrics_rtdetr.json
cp /content/runs/yolo11s_ppe/results.csv results/train_yolo11s.csv; cp /content/runs/rtdetr_l_ppe/results.csv results/train_rtdetr_l.csv
cp /content/runs/stage1/results.csv results/train_stage1.csv
echo EVAL_DONE
