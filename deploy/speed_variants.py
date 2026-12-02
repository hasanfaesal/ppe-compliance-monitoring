"""Re-measure model latency of every variant on an otherwise idle CPU (100 local test frames, batch 1)."""
import json, glob, sys, numpy as np
from ultralytics import YOLO
imgs = sorted(glob.glob(sys.argv[1] + "/*.jpg"))[:100]; V = json.load(open("results/d2_variants.json")); out = {}
for k, v in V.items():
    m = YOLO(v["weights"], task="detect"); dev = "intel:cpu" if "openvino" in v["weights"] else "cpu"; sz = v["imgsz"]
    for p in imgs[:5]: m.predict(p, imgsz=sz, device=dev, verbose=False)
    sp = [m.predict(p, imgsz=sz, device=dev, verbose=False)[0].speed for p in imgs]
    out[k] = {"ms_inference": round(float(np.mean([s["inference"] for s in sp])), 2), "ms_total": round(float(np.mean([sum(s.values()) for s in sp])), 2)}
    print(k, out[k], flush=True)
json.dump(out, open("results/d2_speed.json", "w"), indent=1)
