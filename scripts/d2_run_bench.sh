cd "$(dirname "$0")/.."; PY=../d2/venv/bin/python; V=../d2/bf21_240_1080p.mp4
for cfg in "openvino 640 0" "openvino 960 0" "ort 640 0" "openvino 640 4" "ort 640 4" "openvino 640 2" "openvino 960 4"; do
  set -- $cfg; TS=""; [ $3 -gt 0 ] && TS="taskset -c 0-$(($3-1))"; $TS $PY deploy/bench_device.py --video $V --backend $1 --imgsz $2 --frames 600 --out results/bench/box_$1_$2_t$3 > /dev/null 2>&1; echo "done $cfg"
done
# precision sweep at 640 (all threads): FP32 / FP16 / INT8 OpenVINO through the full pipeline
for t in fp32 fp16; do mkdir -p /tmp/ex_$t; ln -sfn $PWD/weights/export/yolo11s_ppe_640_${t}_openvino_model /tmp/ex_$t/yolo11s_ppe_640_int8_openvino_model
  $PY deploy/bench_device.py --video $V --backend openvino --exp /tmp/ex_$t --imgsz 640 --frames 600 --out results/bench/box_openvino_640_t0_$t > /dev/null 2>&1; echo "done $t"; done
echo BENCH_DONE
