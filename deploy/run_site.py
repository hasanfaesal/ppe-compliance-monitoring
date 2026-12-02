"""Site runner: pipeline + alert store + local dashboard, with privacy rules applied before anything is written.

  python deploy/run_site.py --video cam1.mp4 --zone configs/zone_bf21_slab.json --model weights/export/yolo11s_ppe_640_int8_openvino_model

* Each alert writes ONE snapshot (heads of every person pixelated -> no identifiable faces), plus a JSON record
  (timestamp, camera, zone, track id, violation, duration) to <store>/alerts.jsonl.
* The dashboard is a static, auto-refreshing HTML page <store>/index.html (open it in any browser; nothing leaves the PC).
* Raw video is never stored. Records/snapshots older than --retention_days are deleted at start-up and every hour.
"""
import argparse, json, os, time, glob, html, datetime as dt
from pathlib import Path
import cv2, numpy as np
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe.pipeline import Pipeline

def blur_heads(img, boxes, frac=0.28):
    """Pixelate the head region (top `frac` of every person box, widened 10%) -- privacy by default for every snapshot."""
    H, W = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        w = x2 - x1; hx1, hx2 = int(max(0, x1 - .05 * w)), int(min(W, x2 + .05 * w))
        hy1, hy2 = int(max(0, y1 - .05 * (y2 - y1))), int(min(H, y1 + frac * (y2 - y1)))
        roi = img[hy1:hy2, hx1:hx2]
        if roi.size == 0: continue
        s = max(1, min(roi.shape[:2]) // 6)
        img[hy1:hy2, hx1:hx2] = cv2.resize(cv2.resize(roi, (max(1, roi.shape[1] // s), max(1, roi.shape[0] // s))), (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img

def purge(store, days):
    cut = time.time() - days * 86400; n = 0
    for f in glob.glob(f"{store}/snapshots/*.jpg"):
        if os.path.getmtime(f) < cut: os.remove(f); n += 1
    p = Path(store) / "alerts.jsonl"
    if p.exists():
        keep = [l for l in p.read_text().splitlines() if l and json.loads(l)["wall_time_unix"] >= cut]
        p.write_text("\n".join(keep) + ("\n" if keep else ""))
    return n

def dashboard(store, stats):
    recs = [json.loads(l) for l in (Path(store) / "alerts.jsonl").read_text().splitlines() if l] if (Path(store) / "alerts.jsonl").exists() else []
    rows = "".join(f"<tr><td>{html.escape(r['wall_time'])}</td><td>{html.escape(r['camera'])}</td><td>{html.escape(r['zone'])}</td>"
                   f"<td>ID{r['track_id']}</td><td class=v>{r['violation']}</td><td>{r['video_time_s']:.1f}s</td><td>{r['duration_s']:.1f}s</td>"
                   f"<td><a href='snapshots/{r['snapshot']}'><img src='snapshots/{r['snapshot']}'></a></td></tr>" for r in reversed(recs[-200:]))
    s = " | ".join(f"{k}: {v}" for k, v in stats.items())
    Path(store, "index.html").write_text(f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=5><title>PPE alerts</title>
<style>body{{font-family:sans-serif;margin:20px;background:#f6f7f9}}table{{border-collapse:collapse;background:#fff}}td,th{{border:1px solid #ddd;padding:6px}}
img{{height:110px}}.v{{color:#c00;font-weight:bold}}</style><h2>PPE compliance - local alert dashboard</h2><p>{html.escape(s)}</p>
<p>Snapshots have all heads pixelated. No video is stored. Records kept {stats.get('retention_days','?')} days; visible to the site safety officer only.</p>
<table><tr><th>time</th><th>camera</th><th>zone</th><th>track</th><th>violation</th><th>video t</th><th>lasted</th><th>snapshot</th></tr>{rows}</table>""")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--zone", required=True); ap.add_argument("--camera", default="cam1")
    ap.add_argument("--model", default="weights/export/yolo11s_ppe_640_int8_openvino_model"); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="intel:cpu"); ap.add_argument("--store", default="site_store"); ap.add_argument("--retention_days", type=float, default=30)
    ap.add_argument("--stride", type=int, default=1, help="process every n-th frame (timers use real time)")
    ap.add_argument("--max_s", type=float, default=0)
    ap.add_argument("--verify", type=float, default=0, help="CLIP head check before a no_helmet alert; threshold (0 = off, 0.48 calibrated)")
    a = ap.parse_args()
    ver = None
    if a.verify:
        from ppe.verify import HeadVerifier; ver = HeadVerifier(thr=a.verify)
    n_supp = 0
    os.makedirs(f"{a.store}/snapshots", exist_ok=True); purge(a.store, a.retention_days)
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; W, H = int(cap.get(3)), int(cap.get(4))
    zj = json.load(open(a.zone)); zone = np.array(zj["zone"], np.float32) * [W, H]
    dev = a.device if "openvino" in a.model else "cpu"
    p = Pipeline(a.model, zone, fps / a.stride, a.imgsz, 0.25, device=dev)
    idx = 0; k = 0; T0 = time.time(); last_purge = time.time(); n_alerts = 0
    while True:
        if idx % a.stride:            # skipped frame: grab only (no full decode/convert)
            if not cap.grab(): break
            idx += 1; continue
        ok, frame = cap.read()
        if not ok or (a.max_s and idx / fps > a.max_s): break
        if True:
            r, tracked, new = p.step(frame, k); k += 1
            for al in new:
                if ver is not None and al["violation"] == "no_helmet":
                    pnh = ver.p_no_helmet(__import__("ppe.verify", fromlist=["head_crop"]).head_crop(frame, al["box"])); al["p_no_helmet"] = round(pnh, 3)
                    if pnh < ver.thr:
                        n_supp += 1
                        with open(f"{a.store}/suppressed.jsonl", "a") as f: f.write(json.dumps({"camera": a.camera, "video_time_s": round(idx / fps, 2), "track_id": al["track_id"], "p_no_helmet": round(pnh, 3), "box_norm": [round(float(al["box"][0]) / W, 4), round(float(al["box"][1]) / H, 4), round(float(al["box"][2]) / W, 4), round(float(al["box"][3]) / H, 4)]}) + "\n")
                        continue
                snap = frame.copy(); pb = r.boxes.xyxy.cpu().numpy()[r.boxes.cls.cpu().numpy() == 0]
                snap = blur_heads(snap, pb); x1, y1, x2, y2 = map(int, al["box"])
                cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(snap, f"ID{al['track_id']} {al['violation']}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                name = f"{a.camera}_{int(time.time()*1000)}_id{al['track_id']}_{al['violation']}.jpg"
                cv2.imwrite(f"{a.store}/snapshots/{name}", cv2.resize(snap, (960, int(960 * H / W))), [cv2.IMWRITE_JPEG_QUALITY, 85])
                now = time.time(); vt = idx / fps
                rec = {"wall_time": dt.datetime.now().isoformat(timespec="seconds"), "wall_time_unix": now, "camera": a.camera,
                       "zone": zj.get("name", "zone"), "track_id": al["track_id"], "violation": al["violation"], "video_time_s": round(vt, 2),
                       "duration_s": al["duration_s"], "snapshot": name, "box_norm": [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)], "source": os.path.basename(a.video)}
                with open(f"{a.store}/alerts.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
                n_alerts += 1
            if k % 50 == 0:
                dashboard(a.store, {"camera": a.camera, "processed_s": round(idx / fps, 1), "alerts": n_alerts, "fps": round(k / (time.time() - T0), 1), "retention_days": a.retention_days})
            if time.time() - last_purge > 3600: purge(a.store, a.retention_days); last_purge = time.time()
        idx += 1
    st = {"camera": a.camera, "source": os.path.basename(a.video), "processed_s": round(idx / fps, 1), "alerts": n_alerts,
          "fps": round(k / (time.time() - T0), 1), "retention_days": a.retention_days, "suppressed_by_verifier": n_supp}
    dashboard(a.store, st); print(json.dumps(st))
    json.dump({**st, "workers": p.engine.records()}, open(f"{a.store}/run_{a.camera}_{Path(a.video).stem}.json", "w"), indent=1)

if __name__ == "__main__": main()
