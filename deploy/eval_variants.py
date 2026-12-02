"""Accuracy and CPU speed of every deployment variant (PyTorch FP32, ONNX Runtime FP32, OpenVINO FP32/FP16/INT8) on the
held-out test sets. Recall is read at a FIXED confidence of 0.25 (the deployment threshold) as well as Ultralytics' max-F1 point.
  python deploy/eval_variants.py --exp weights/export --data combined=d2/test_combined.yaml local=... --out results/d2_variants.json
"""
import argparse, json, glob, time, os
import numpy as np
from ultralytics import YOLO
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
ap = argparse.ArgumentParser(); ap.add_argument("--pt", default="weights/yolo11s_ppe.pt"); ap.add_argument("--exp", default="weights/export")
ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 960])
ap.add_argument("--speed_images", default=None); ap.add_argument("--out", default="results/d2_variants.json"); a = ap.parse_args()
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
def r_at(v, conf=0.25):
    # recall per class at a fixed confidence from the PR data Ultralytics keeps (curves: recall vs confidence)
    out = {}
    try:
        px = np.linspace(0, 1, 1000); i = int(conf * 1000)
        for c, rc in zip(v.box.ap_class_index, v.box.r_curve): out[NAMES[int(c)]] = round(float(rc[i]), 3)
    except Exception as e: out["err"] = str(e)
    return out
for sz in a.imgsz:
    variants = [("PyTorch FP32", a.pt)] + [(n, f"{a.exp}/{os.path.basename(a.pt)[:-3]}_{sz}_{t}") for n, t in
               [("ONNX Runtime FP32", "fp32.onnx"), ("OpenVINO FP32", "fp32_openvino_model"), ("OpenVINO FP16", "fp16_openvino_model"), ("OpenVINO INT8", "int8_openvino_model")]]
    for name, w in variants:
        key = f"{name} @{sz}"
        if key in res: print("skip", key); continue
        m = YOLO(w, task="detect"); dev = "intel:cpu" if "openvino" in w else "cpu"; R = {"weights": w, "imgsz": sz}
        for pair in a.data:
            ds, y = pair.split("=")
            v = m.val(data=y, split="test", imgsz=sz, batch=1, conf=0.001, iou=0.6, device=dev, plots=False, verbose=False, project="/tmp/ev", name="t", exist_ok=True)
            b = v.box
            R[ds] = {"mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4),
                     "R_maxF1": {NAMES[int(c)]: round(float(b.r[i]), 3) for i, c in enumerate(b.ap_class_index)}, "R_at_0.25": r_at(v)}
        imgs = sorted(glob.glob((a.speed_images or "") + "/*.jpg"))[:100]
        if imgs:
            for p in imgs[:5]: m.predict(p, imgsz=sz, device=dev, verbose=False)
            sp = [m.predict(p, imgsz=sz, device=dev, verbose=False)[0].speed for p in imgs]
            R["ms_inference"] = round(float(np.mean([s["inference"] for s in sp])), 2)
            R["ms_total"] = round(float(np.mean([sum(s.values()) for s in sp])), 2)
        sz_mb = sum(os.path.getsize(f) for f in glob.glob(w + "/*")) if os.path.isdir(w) else os.path.getsize(w)
        R["size_mb"] = round(sz_mb / 2**20, 1); res[key] = R; print(key, json.dumps(R))
        json.dump(res, open(a.out, "w"), indent=1)
