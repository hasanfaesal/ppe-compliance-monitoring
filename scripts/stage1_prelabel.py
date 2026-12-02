"""Stage 1: quick public-only YOLO11s model, then model-assisted pre-labels for the local site frames.
Person boxes are additionally proposed by COCO-pretrained YOLO11x (high person recall) and merged by NMS.
Pre-labels are then reviewed and corrected by hand (see docs/labelling.md)."""
import os, glob, torch, torchvision
from ultralytics import YOLO
R = "/content"
yaml = f"""path: {R}/datasets
train: public_rfs/images
val: public/val/images
test: public/test/images
names: [person, helmet, no_helmet, vest, no_vest]
"""
open(f"{R}/stage1.yaml", "w").write(yaml)
m = YOLO("yolo11s.pt")
m.train(data=f"{R}/stage1.yaml", epochs=20, imgsz=640, batch=32, seed=0, workers=8, project=f"{R}/runs", name="stage1", exist_ok=True, plots=False)
best = YOLO(f"{R}/runs/stage1/weights/best.pt"); coco = YOLO("yolo11x.pt")
os.makedirs(f"{R}/prelabels", exist_ok=True)
for p in sorted(glob.glob(f"{R}/local/images/*.jpg")):
    r = best.predict(p, imgsz=1280, conf=0.25, verbose=False)[0]
    rc = coco.predict(p, imgsz=1280, conf=0.30, classes=[0], verbose=False)[0]
    b = r.boxes; xyxy = b.xyxy.cpu(); cl = b.cls.cpu().long(); sc = b.conf.cpu()
    pb = torch.cat([xyxy[cl == 0], rc.boxes.xyxy.cpu()]); ps = torch.cat([sc[cl == 0], rc.boxes.conf.cpu()])
    keep = torchvision.ops.nms(pb, ps, 0.5) if len(pb) else torch.zeros(0, dtype=torch.long)
    boxes = [(0, *pb[k].tolist()) for k in keep] + [(int(c), *x.tolist()) for c, x in zip(cl, xyxy) if c != 0]
    H, W = r.orig_shape
    with open(f"{R}/prelabels/{os.path.basename(p)[:-4]}.txt", "w") as f:
        for c, x1, y1, x2, y2 in boxes:
            f.write(f"{c} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}\n")
print("prelabels done")
