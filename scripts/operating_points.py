"""Per-class recall / precision at fixed confidence thresholds, read from the IoU-0.5 recall/precision curves of
ultralytics val (conf 0.001, NMS IoU 0.6, imgsz 640, CPU) -> results/operating_points.json (used by make_numbers.py).
usage: python scripts/operating_points.py [weights ...]   (datasets: ../d2/test_{combined,local}.yaml)"""
import json, os, sys
from ultralytics import YOLO, RTDETR
W = sys.argv[1:] or ["weights/yolo11s_ppe.pt", "weights/rtdetr_l_ppe.pt"]
P = "results/operating_points.json"; out = json.load(open(P)) if os.path.exists(P) else {}
names = ["person", "helmet", "no_helmet", "vest", "no_vest"]
for w in W:
    m = RTDETR(w) if "detr" in w else YOLO(w)
    for ds in ["combined", "local"]:
        v = m.val(data=f"../d2/test_{ds}.yaml", split="test", imgsz=640, batch=8, conf=0.001, iou=0.6, device="cpu",
                  plots=False, verbose=False, project="/tmp/ev", name="op", exist_ok=True)
        b = v.box
        for c in (0.05, 0.10, 0.25):
            i = int(c * 1000)
            out[f"{w}|{ds}|{c}"] = {names[int(k)]: (round(float(rc[i]), 3), round(float(pc[i]), 3)) for k, rc, pc in zip(b.ap_class_index, b.r_curve, b.p_curve)}
json.dump(out, open(P, "w"), indent=1)
for k, v in out.items(): print(k, v.get("person"), v.get("no_helmet"))
