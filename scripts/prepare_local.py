"""Split the self-labelled site frames into train/val/test and add 2x2 tiles of the training frames
(small-object fix: a 1080p frame shrunk to 640 makes helmets ~8 px; a 960x540 tile doubles that)."""
import glob, os, shutil, random, argparse
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--src", default="/content/local_labelled"); ap.add_argument("--out", default="/content/datasets/local")
a = ap.parse_args(); random.seed(0)
imgs = sorted(glob.glob(f"{a.src}/images/*.jpg"))
train = [p for p in imgs if os.path.basename(p).startswith("train_")]; test = [p for p in imgs if os.path.basename(p).startswith("test_")]
random.shuffle(train); val = sorted(train[:10]); train = sorted(train[10:])
lab = lambda p: p.replace("/images/", "/labels/")[:-4] + ".txt"
def put(split, p, im=None, lines=None, name=None):
    os.makedirs(f"{a.out}/{split}/images", exist_ok=True); os.makedirs(f"{a.out}/{split}/labels", exist_ok=True)
    name = name or os.path.basename(p)[:-4]
    if im is None: shutil.copy(p, f"{a.out}/{split}/images/{name}.jpg"); lines = open(lab(p)).read().splitlines()
    else: im.save(f"{a.out}/{split}/images/{name}.jpg", quality=92)
    open(f"{a.out}/{split}/labels/{name}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
for s, L in [("train", train), ("val", val), ("test", test)]:
    for p in L: put(s, p)
for p in train:
    im = Image.open(p); W, H = im.size; tw, th = int(W * 0.55), int(H * 0.55)
    boxes = [list(map(float, l.split())) for l in open(lab(p)) if l.strip()]
    for k, (ox, oy) in enumerate([(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]):
        lines = []
        for c, x, y, w, h in boxes:
            x1, y1, x2, y2 = (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H
            cx1, cy1, cx2, cy2 = max(x1, ox), max(y1, oy), min(x2, ox + tw), min(y2, oy + th)
            if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < 0.4 * (x2 - x1) * (y2 - y1): continue
            lines.append(f"{int(c)} {((cx1+cx2)/2-ox)/tw:.6f} {((cy1+cy2)/2-oy)/th:.6f} {(cx2-cx1)/tw:.6f} {(cy2-cy1)/th:.6f}")
        put("train", p, im.crop((ox, oy, ox + tw, oy + th)), lines, os.path.basename(p)[:-4] + f"_tile{k}")
for s in ["train", "val", "test"]: print(s, len(glob.glob(f"{a.out}/{s}/images/*.jpg")))
