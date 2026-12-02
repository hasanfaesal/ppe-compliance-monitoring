"""Download and merge the public PPE datasets into one YOLO dataset.

Classes (unified): 0 person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest
Sources:
  * Roboflow-100 construction-safety-gsnvb (CC BY 4.0) via HF Francesco/construction-safety-gsnvb
  * Roboflow Universe vincentspace/ppe-detection-1-cniwr v2 (CC BY 4.0) via HF VincentGOURBIN/ppe-detection
"""
import json, os, shutil, tarfile, glob, argparse, collections
from huggingface_hub import hf_hub_download, snapshot_download

NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
RF100_MAP = {1: 1, 2: 2, 3: 4, 4: 0, 5: 3}          # coco cat id -> unified (0 = supercategory, dropped)
VG_MAP = {0: 1, 1: 2, 2: 4, 3: 0, 4: 3}             # helmet,no-helmet,no-vest,person,vest

def write_split(out, split, img_src, name, lines):
    os.makedirs(f"{out}/{split}/images", exist_ok=True); os.makedirs(f"{out}/{split}/labels", exist_ok=True)
    shutil.copy(img_src, f"{out}/{split}/images/{name}.jpg")
    with open(f"{out}/{split}/labels/{name}.txt", "w") as f: f.write("\n".join(lines) + ("\n" if lines else ""))

def rf100(out, cache):
    tgz = hf_hub_download("Francesco/construction-safety-gsnvb", "dataset.tar.gz", repo_type="dataset", cache_dir=cache)
    ex = f"{cache}/rf100"; os.makedirs(ex, exist_ok=True)
    with tarfile.open(tgz) as t: t.extractall(ex)
    root = glob.glob(f"{ex}/**/construction-safety-gsnvb", recursive=True)[0]
    for split, osplit in [("train", "train"), ("valid", "val"), ("test", "test")]:
        j = json.load(open(f"{root}/{split}/_annotations.coco.json"))
        anns = collections.defaultdict(list)
        for a in j["annotations"]: anns[a["image_id"]].append(a)
        for im in j["images"]:
            W, H = im["width"], im["height"]; lines = []
            for a in anns[im["id"]]:
                if a["category_id"] not in RF100_MAP: continue
                x, y, w, h = a["bbox"]
                lines.append(f"{RF100_MAP[a['category_id']]} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
            write_split(out, osplit, f"{root}/{split}/{im['file_name']}", "rf100_" + os.path.splitext(im["file_name"])[0][:80], lines)

def vg(out, cache):
    root = snapshot_download("VincentGOURBIN/ppe-detection", repo_type="dataset", local_dir=f"{cache}/vg", max_workers=32)
    for split, osplit in [("train", "train"), ("valid", "val"), ("test", "test")]:
        for img in glob.glob(f"{root}/{split}/images/*.jpg"):
            stem = os.path.splitext(os.path.basename(img))[0]
            lab = f"{root}/{split}/labels/{stem}.txt"; lines = []
            if os.path.exists(lab):
                for l in open(lab):
                    p = l.split()
                    if len(p) == 5 and int(p[0]) in VG_MAP: lines.append(" ".join([str(VG_MAP[int(p[0])])] + p[1:]))
            write_split(out, osplit, img, "vg_" + stem[:80], lines)

def stats(out):
    for s in ["train", "val", "test"]:
        c = collections.Counter(); n = 0
        for f in glob.glob(f"{out}/{s}/labels/*.txt"):
            n += 1
            for l in open(f): c[NAMES[int(l.split()[0])]] += 1
        print(s, n, dict(c))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="datasets/public"); ap.add_argument("--cache", default="/tmp/ppecache")
    a = ap.parse_args(); rf100(a.out, a.cache); vg(a.out, a.cache); stats(a.out)
