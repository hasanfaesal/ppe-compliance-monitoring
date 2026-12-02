#!/bin/bash
# Stage 2: final detectors on public + local data. Runs in the background; ultralytics saves last.pt every epoch,
# so an interrupted run is resumed with `resume=True` (see RESUME below).
set -x
cd /content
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
# Epoch budget = equal GPU time: YOLO11s 25 epochs, RT-DETR-L 12 epochs (~3.5x slower per epoch).
# The reported RT-DETR run was 1 epoch + 11 epochs fine-tuned from that checkpoint (warmup_epochs=1 close_mosaic=4),
# because a resume with changed epochs gave broken losses; see scripts/rtdetr_finetune_after_resume_fail.sh.
run() { # name model epochs [extra args]
  if [ -f runs/$1/weights/last.pt ] && [ ! -f runs/$1/weights/done ]; then
    yolo detect train resume model=runs/$1/weights/last.pt
  elif [ ! -f runs/$1/weights/done ]; then
    yolo detect train model=$2 data=final.yaml epochs=$3 imgsz=640 batch=16 seed=0 deterministic=False workers=8 project=/content/runs name=$1 exist_ok=True plots=True patience=100 cache=ram $4
  fi
  touch runs/$1/weights/done
}
run yolo11s_ppe yolo11s.pt 25
run rtdetr_l_ppe rtdetr-l.pt 12 "close_mosaic=4"
echo ALL_DONE
