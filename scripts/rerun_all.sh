#!/bin/bash
# Full re-run on a fresh Colab VM: data prep -> both detectors in parallel on one GPU -> final eval.
set -x
cd /content
pip -q install ultralytics==8.3.253 lap==0.5.14 motmetrics==1.4.0
mkdir -p repo && tar xzf code.tgz -C repo && cp repo/scripts/*.py repo/scripts/*.sh /content/
[ -f bf21.webm ] || curl -sL -A "PPE-student-project/1.0 (hasan7faisal@gmail.com)" -o bf21.webm "https://upload.wikimedia.org/wikipedia/commons/a/ab/Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_21.webm"
[ -d datasets/public/test ] || python prepare_public.py --out /content/datasets/public > prep.log 2>&1
unzip -qo local_labelled.zip
python prepare_local.py
python build_trainset.py --srcs datasets/public/train --local datasets/local/train --local_weight 3 --t 0.6 --out datasets/final_rfs
cat > final.yaml <<Y
path: /content/datasets
train: final_rfs/images
val: [public/val/images, local/val/images]
test: [public/test/images, local/test/images]
names: [person, helmet, no_helmet, vest, no_vest]
Y
for s in public local; do cat > test_$s.yaml <<Y
path: /content/datasets
train: final_rfs/images
val: $s/test/images
test: $s/test/images
names: [person, helmet, no_helmet, vest, no_vest]
Y
done
mkdir -p runs/stage1/weights && cp stage1_best.pt runs/stage1/weights/best.pt
tr() { if [ -f runs/$1/weights/last.pt ]; then yolo detect train resume model=runs/$1/weights/last.pt; else
  yolo detect train model=$2 data=final.yaml epochs=25 imgsz=640 batch=16 seed=0 workers=6 project=/content/runs name=$1 exist_ok=True plots=True cache=ram; fi; }
tr yolo11s_ppe yolo11s.pt > train_yolo.log 2>&1 &
tr rtdetr_l_ppe rtdetr-l.pt > train_rtdetr.log 2>&1 &
wait
mkdir -p mot && cp mot_gt.txt mot/gt.txt
bash repo/scripts/final_eval.sh > final_eval.log 2>&1
echo ALL_FINISHED
