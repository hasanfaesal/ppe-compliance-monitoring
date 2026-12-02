"""Model-assisted ground truth for the tracking clip: COCO YOLO11x persons at full resolution + BoT-SORT,
kept every STEP frames, then reviewed/corrected by hand (ID swaps fixed, false boxes removed)."""
import cv2, sys, json
from ultralytics import YOLO
video, start, dur, step, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cap = cv2.VideoCapture(video); fps = cap.get(5); cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
m = YOLO("yolo11x.pt"); rows = []
for i in range(int(dur * fps)):
    ok, f = cap.read()
    if not ok: break
    r = m.track(f, imgsz=1920, conf=0.3, classes=[0], persist=True, tracker="botsort.yaml", verbose=False)[0]
    if i % step == 0:
        cv2.imwrite(f"{out}/frames/{i+1:06d}.jpg", f)
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), t in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
                rows.append(f"{i+1},{t},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},1,1,1")
open(f"{out}/gt_auto.txt", "w").write("\n".join(rows) + "\n"); print(len(rows), "boxes; fps", fps)
