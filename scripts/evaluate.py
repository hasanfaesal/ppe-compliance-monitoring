"""Evaluate detectors on the held-out test sets with the same settings and the same GPU.
Reports mAP@0.5, mAP@0.5:0.95, per-class P/R (ultralytics: at the max-F1 confidence), and fps (batch 1)."""
import json, time, glob, argparse, torch, numpy as np
from ultralytics import YOLO, RTDETR
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]

def load(w): return RTDETR(w) if "detr" in w.lower() else YOLO(w)

def fps(model, imgs, imgsz, half):
    for p in imgs[:10]: model.predict(p, imgsz=imgsz, half=half, verbose=False)
    torch.cuda.synchronize(); t = time.perf_counter(); sp = []
    for p in imgs:
        r = model.predict(p, imgsz=imgsz, half=half, verbose=False)[0]; sp.append(r.speed)
    torch.cuda.synchronize(); T = time.perf_counter() - t
    inf = np.mean([s["inference"] for s in sp]); tot = np.mean([sum(s.values()) for s in sp])
    return {"fps_model_only": round(1000 / inf, 1), "fps_pre+inf+post": round(1000 / tot, 1), "fps_wall_incl_io": round(len(imgs) / T, 1)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="name=yaml pairs; the yaml's 'test' split is used")
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--fps_images", default="/content/datasets/public/test/images")
    a = ap.parse_args(); res = {"gpu": torch.cuda.get_device_name(0), "imgsz": a.imgsz, "models": {}}
    for w in a.weights:
        m = load(w); R = {}
        for pair in a.data:
            name, y = pair.split("=")
            v = m.val(data=y, split="test", imgsz=a.imgsz, batch=16, conf=0.001, iou=0.6, plots=False, verbose=False, project="/content/runs/eval", name="tmp", exist_ok=True)
            b = v.box; per = {}
            for i, c in enumerate(b.ap_class_index):
                per[NAMES[int(c)]] = {"P": round(float(b.p[i]), 3), "R": round(float(b.r[i]), 3), "AP50": round(float(b.ap50[i]), 3), "AP50_95": round(float(b.ap[i]), 3)}
            R[name] = {"mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4), "per_class": per,
                       "n_instances": {NAMES[int(c)]: int(n) for c, n in zip(range(5), v.nt_per_class)} if hasattr(v, "nt_per_class") else None}
        imgs = sorted(glob.glob(a.fps_images + "/*.jpg"))[:200]
        R["speed_fp32"] = fps(m, imgs, a.imgsz, False); R["speed_fp16"] = fps(m, imgs, a.imgsz, True)
        R["params_M"] = round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2)
        res["models"][w] = R; print(w, json.dumps(R, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
