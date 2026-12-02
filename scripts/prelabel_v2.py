"""Model-assisted pre-labels v2 for the site frames (higher recall for small, far-away workers).
persons : COCO YOLO11x @1920 (conf 0.25) + stage-1 PPE model persons, merged by NMS
PPE     : stage-1 model on the full frame @1280 + on 2x2 overlapping tiles @960, merged by class-wise NMS
Output: YOLO txt per frame -> reviewed by hand per person crop (scripts/review_crops.py)."""
import glob, os, torch, torchvision
from ultralytics import YOLO
R = "/content"; st1 = YOLO(f"{R}/runs/stage1/weights/best.pt"); coco = YOLO("yolo11x.pt")
os.makedirs(f"{R}/prelabels2", exist_ok=True)
def run(m, img, imgsz, conf, classes=None, off=(0, 0)):
    r = m.predict(img, imgsz=imgsz, conf=conf, classes=classes, verbose=False)[0].boxes
    xy = r.xyxy.cpu().clone(); xy[:, [0, 2]] += off[0]; xy[:, [1, 3]] += off[1]
    return xy, r.cls.cpu().long(), r.conf.cpu()
for p in sorted(glob.glob(f"{R}/local/images/*.jpg")):
    import cv2; im = cv2.imread(p); H, W = im.shape[:2]
    outs = [run(st1, im, 1280, 0.25), run(coco, im, 1920, 0.25, [0])]
    tw, th = int(W * 0.55), int(H * 0.55)
    for ox, oy in [(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]:
        outs.append(run(st1, im[oy:oy + th, ox:ox + tw], 960, 0.3, off=(ox, oy)))
    xy = torch.cat([o[0] for o in outs]); cl = torch.cat([o[1] for o in outs]); sc = torch.cat([o[2] for o in outs])
    keep = torchvision.ops.batched_nms(xy, sc, cl, 0.45)
    # cross-class NMS inside the head pair and the torso pair (helmet vs no_helmet etc.)
    grp = torch.where(cl[keep] <= 0, 0, torch.where(cl[keep] <= 2, 1, 2))
    keep = keep[torchvision.ops.batched_nms(xy[keep], sc[keep], grp, 0.6)]
    with open(f"{R}/prelabels2/{os.path.basename(p)[:-4]}.txt", "w") as f:
        for k in keep:
            x1, y1, x2, y2 = xy[k].tolist()
            f.write(f"{int(cl[k])} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f} {float(sc[k]):.3f}\n")
print("done")
