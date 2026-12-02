"""Robustness stress test: low light, motion blur and noise applied in code to the held-out test frames.
Builds <out>/<condition>/{images,labels} (labels copied unchanged), evaluates the deployed model on each, and evaluates the
fix for the weakest condition (pre-processing applied to the degraded frames before the detector).
  python deploy/robustness.py --model weights/export/yolo11s_ppe_640_int8_openvino_model --src d2/datasets --out d2/stress
"""
import argparse, glob, json, os, shutil
import cv2, numpy as np
from ultralytics import YOLO
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
rng = np.random.default_rng(0)

def low_light(im, gain=0.25, gamma=1.8):   # night-like: darker + crushed shadows + sensor noise
    x = (im / 255.0) ** gamma * gain; x = x + rng.normal(0, 0.01, x.shape)
    return np.clip(x * 255, 0, 255).astype(np.uint8)
def motion_blur(im, k=15):                 # horizontal camera/worker motion, kernel length relative to 1080p
    k = max(5, int(round(k * im.shape[1] / 1920)) | 1); K = np.zeros((k, k), np.float32); K[k // 2, :] = 1.0 / k
    return cv2.filter2D(im, -1, K)
def noise(im, sigma=25):                    # Gaussian sensor noise (sigma on 0-255)
    return np.clip(im.astype(np.float32) + rng.normal(0, sigma, im.shape), 0, 255).astype(np.uint8)
COND = {"clean": lambda im: im, "low_light": low_light, "motion_blur": motion_blur, "noise": noise}

def enhance_low_light(im):                  # fix: gamma lift + CLAHE on L channel
    x = ((im / 255.0) ** (1 / 2.2) * 255).astype(np.uint8)
    lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB); lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
def denoise(im): return cv2.bilateralFilter(cv2.medianBlur(im, 3), 5, 40, 5)
def deblur(im):                              # unsharp mask
    g = cv2.GaussianBlur(im, (0, 0), 2.0); return cv2.addWeighted(im, 1.8, g, -0.8, 0)
FIX = {"low_light": ("gamma+CLAHE enhancement", enhance_low_light), "noise": ("median+bilateral denoise", denoise),
       "motion_blur": ("unsharp-mask sharpening", deblur)}

def build(src, out, name, fn, sets):
    for s in sets:
        d = f"{out}/{name}/{s.replace('/', '_')}"
        if os.path.isdir(d + "/images"): continue
        os.makedirs(d + "/images"); shutil.copytree(f"{src}/{s}/labels", d + "/labels")
        for p in glob.glob(f"{src}/{s}/images/*"):
            cv2.imwrite(d + "/images/" + os.path.basename(p), fn(cv2.imread(p)), [cv2.IMWRITE_JPEG_QUALITY, 95])

def evaluate(model, out, name, sets, imgsz, dev):
    y = f"{out}/{name}.yaml"
    open(y, "w").write(f"path: {os.path.abspath(out)}/{name}\ntrain: {sets[0].replace('/', '_')}/images\nval: {sets[0].replace('/', '_')}/images\n"
                       f"test: [{', '.join(s.replace('/', '_') + '/images' for s in sets)}]\nnames: {NAMES}\n")
    v = YOLO(model, task="detect").val(data=y, split="test", imgsz=imgsz, batch=1, conf=0.001, iou=0.6, device=dev, plots=False, verbose=False, project="/tmp/ev", name="r", exist_ok=True)
    b = v.box; i25 = 250
    return {"mAP50": round(float(b.map50), 4), "R_maxF1": {NAMES[int(c)]: round(float(b.r[i]), 3) for i, c in enumerate(b.ap_class_index)},
            "R_at_0.25": {NAMES[int(c)]: round(float(rc[i25]), 3) for c, rc in zip(b.ap_class_index, b.r_curve)}}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--src", default="d2/datasets")
    ap.add_argument("--out", default="d2/stress"); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sets", nargs="+", default=["public/test", "local/test"]); ap.add_argument("--res", default="results/d2_robustness.json")
    a = ap.parse_args(); dev = "intel:cpu" if "openvino" in a.model else "cpu"; R = {"model": a.model, "imgsz": a.imgsz, "conditions": {}}
    for name, fn in COND.items():
        build(a.src, a.out, name, fn, a.sets); R["conditions"][name] = evaluate(a.model, a.out, name, a.sets, a.imgsz, dev); print(name, R["conditions"][name])
    deg = {k: v for k, v in R["conditions"].items() if k != "clean"}
    key = lambda k: (deg[k]["R_at_0.25"].get("person", 0) + deg[k]["R_at_0.25"].get("no_helmet", 0))
    worst = min(deg, key=key); R["weakest"] = worst; R["fixes"] = {}
    for name in [worst] + [k for k in deg if k != worst]:   # evaluate the fix for every condition, the weakest one is the required one
        desc, f = FIX[name]
        build(a.out + "/" + name, a.out, name + "_fixed", f, [s.replace('/', '_') for s in a.sets])
        R["fixes"][name] = {"method": desc, **evaluate(a.model, a.out, name + "_fixed", [s.replace('/', '_') for s in a.sets], a.imgsz, dev)}
        print("fix", name, R["fixes"][name])
    json.dump(R, open(a.res, "w"), indent=1)

if __name__ == "__main__": main()
