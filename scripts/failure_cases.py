"""Collect detector errors on the held-out test sets for error analysis.
For every test image: match predictions (conf>=0.25) to GT per class at IoU 0.5; dump missed GT boxes (FN),
unmatched predictions (FP) and class confusions (pred box of another class on a GT box) as context crops."""
import glob, os, json, sys, cv2, numpy as np
from ultralytics import YOLO
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
w, out = sys.argv[1], sys.argv[2]; dirs = sys.argv[3:]
m = YOLO(w); os.makedirs(out, exist_ok=True); rec = []
def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None] - i + 1e-9)
for d in dirs:
    for p in sorted(glob.glob(f"{d}/images/*.jpg")):
        im = cv2.imread(p); H, W = im.shape[:2]
        lab = p.replace("/images/", "/labels/")[:-4] + ".txt"
        g = np.array([list(map(float, l.split())) for l in open(lab) if l.strip()]).reshape(-1, 5)
        gb = np.stack([(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H, (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H], 1) if len(g) else np.zeros((0, 4))
        gc = g[:, 0].astype(int)
        imgsz = 960 if W > 1000 else 640
        r = m.predict(im, imgsz=imgsz, conf=0.25, verbose=False)[0]
        pb, pc, ps = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
        U = iou(gb, pb) if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
        matched_p = set()
        for i in range(len(gb)):
            same = [j for j in range(len(pb)) if pc[j] == gc[i] and U[i, j] >= 0.5 and j not in matched_p]
            if same: matched_p.add(max(same, key=lambda j: U[i, j])); continue
            other = [j for j in range(len(pb)) if pc[j] != gc[i] and U[i, j] >= 0.5]
            kind = f"confused_as_{NAMES[pc[max(other, key=lambda j: U[i, j])]]}" if other else "missed"
            rec.append(dict(img=p, kind=kind, gt=NAMES[gc[i]], box=gb[i].round(1).tolist(), area_frac=float((gb[i, 2] - gb[i, 0]) * (gb[i, 3] - gb[i, 1]) / (W * H)), mean_lum=float(im.mean())))
        for j in range(len(pb)):
            if j in matched_p or (len(gb) and U[:, j].max() >= 0.5): continue
            rec.append(dict(img=p, kind="false_positive", pred=NAMES[pc[j]], conf=float(ps[j]), box=pb[j].round(1).tolist(), mean_lum=float(im.mean())))
for k, e in enumerate(rec):
    im = cv2.imread(e["img"]); x1, y1, x2, y2 = map(int, e["box"]); bw, bh = x2 - x1, y2 - y1; pad = max(bw, bh, 40)
    c = im[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad].copy()
    cv2.rectangle(c, (x1 - max(0, x1 - pad), y1 - max(0, y1 - pad)), (x2 - max(0, x1 - pad), y2 - max(0, y1 - pad)), (0, 0, 255), 2)
    e["crop"] = f"{out}/{k:04d}_{e['kind']}_{e.get('gt', e.get('pred'))}.jpg"; cv2.imwrite(e["crop"], c)
json.dump(rec, open(f"{out}/errors.json", "w"), indent=1)
from collections import Counter
print(Counter((e["kind"], e.get("gt", e.get("pred"))) for e in rec))
