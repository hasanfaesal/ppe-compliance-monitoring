"""Export the chosen detector for local CPU deployment.
Produces (in weights/export/): ONNX FP32 (ONNX Runtime fallback) and OpenVINO IR in FP32, FP16 and INT8 (NNCF post-training
quantisation, calibrated on the validation split), at one or more input sizes.
  python deploy/export_models.py --weights weights/yolo11s_ppe.pt --data deploy/calib.yaml --imgsz 640 480
"""
import argparse, shutil, os
from pathlib import Path
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument("--weights", default="weights/yolo11s_ppe.pt")
ap.add_argument("--data", default="deploy/calib.yaml"); ap.add_argument("--imgsz", type=int, nargs="+", default=[640])
ap.add_argument("--out", default="weights/export"); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = Path(a.weights).stem
for sz in a.imgsz:
    for fmt, kw, tag in [("onnx", dict(half=False, simplify=True, dynamic=False, opset=17), "fp32.onnx"),
                         ("openvino", dict(half=False), "fp32_openvino_model"), ("openvino", dict(half=True), "fp16_openvino_model"),
                         ("openvino", dict(int8=True, data=a.data, fraction=1.0), "int8_openvino_model")]:
        dst = out / f"{stem}_{sz}_{tag}"
        if dst.exists(): print("exists", dst); continue
        p = Path(YOLO(a.weights).export(format=fmt, imgsz=sz, batch=1, device="cpu", **kw))
        shutil.move(str(p), str(dst)); print("->", dst)
