#!/bin/bash
# Runs on the A100 VM: data prep (same as rerun_all.sh) then RT-DETR-L 24 more epochs from the epoch-1 weights (=25 total), batch 32.
set -x
cd /content
pip -q install ultralytics==8.3.253 lap==0.5.14 motmetrics==1.4.0
tar xzf a100_bundle.tgz
mkdir -p repo && tar xzf code.tgz -C repo && tar xzf code_new.tgz -C repo && cp repo/scripts/*.py repo/scripts/*.sh /content/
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
mkdir -p mot && cp mot_gt.txt mot/gt.txt
echo PREP_DONE
yolo detect train model=/content/rt_ep1_w.pt data=final.yaml epochs=24 imgsz=640 batch=32 seed=0 workers=8 project=/content/runs name=rtdetr_l_ppe exist_ok=True plots=True cache=ram warmup_epochs=1 > train_rtdetr_a100.log 2>&1
echo RT_TRAIN_DONE
