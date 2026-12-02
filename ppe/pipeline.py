"""End-to-end video pipeline: decode -> detect -> ByteTrack(persons) -> associate PPE -> violation logic -> render.

Usage:
  python -m ppe.pipeline --weights weights/yolo11s_ppe.pt --video in.mp4 --zone configs/zone_bf21.json \
      --out out.mp4 [--start 240 --duration 60 --imgsz 960]
"""
import argparse, json, time, os
from types import SimpleNamespace
import cv2, numpy as np
from ultralytics import YOLO, RTDETR
from ultralytics.trackers.byte_tracker import BYTETracker
from . import CLASSES, PERSON
from .association import associate
from .violation import ViolationEngine, Cfg

BT_ARGS = dict(tracker_type="bytetrack", track_high_thresh=0.35, track_low_thresh=0.1, new_track_thresh=0.45,
               track_buffer=50, match_thresh=0.8, fuse_score=True)
COL = {"ok": (60, 200, 60), "warn": (0, 200, 255), "viol": (0, 0, 255), "unk": (200, 200, 200)}

class Pipeline:
    def __init__(self, weights, zone, fps, imgsz=960, conf=0.25, device=None):
        self.model = RTDETR(weights) if "detr" in os.path.basename(weights).lower() else YOLO(weights); self.imgsz = imgsz; self.conf = conf; self.device = device
        self.tracker = BYTETracker(SimpleNamespace(**BT_ARGS), frame_rate=int(round(fps)))
        self.engine = ViolationEngine(zone, Cfg(fps=fps)); self.t = {"detect": 0, "track": 0, "logic": 0}; self.n = 0

    def step(self, frame, idx):
        t0 = time.perf_counter()
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False, device=self.device)[0]
        t1 = time.perf_counter()
        b = r.boxes.cpu(); cls = b.cls.numpy().astype(int)
        pb = b[cls == PERSON]
        tracks = self.tracker.update(pb.numpy(), frame) if len(pb) else np.zeros((0, 8))
        t2 = time.perf_counter()
        tr_boxes = tracks[:, :4] if len(tracks) else np.zeros((0, 4))
        m = cls != PERSON
        assoc = associate(tr_boxes, b.xyxy.numpy()[m], cls[m], b.conf.numpy()[m])
        tracked = [(int(tracks[i, 4]), tr_boxes[i], assoc[i]) for i in range(len(tracks))]
        new = self.engine.update(idx, tracked)
        t3 = time.perf_counter()
        self.t["detect"] += t1 - t0; self.t["track"] += t2 - t1; self.t["logic"] += t3 - t2; self.n += 1
        return r, tracked, new

def draw(frame, eng, r, tracked, alerts_recent, idx, fps, show_ppe=True):
    z = eng.zone.astype(np.int32); ov = frame.copy(); cv2.fillPoly(ov, [z], (0, 0, 255))
    frame = cv2.addWeighted(ov, 0.12, frame, 0.88, 0); cv2.polylines(frame, [z], True, (0, 0, 255), 2)
    if show_ppe:
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int)):
            if c == PERSON: continue
            col = (255, 160, 0) if c in (1, 3) else (255, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)
    for tid, box, a in tracked:
        tr = eng.tracks[tid]; x1, y1, x2, y2 = box.astype(int)
        h, v = tr.slots["helmet"], tr.slots["vest"]
        if (h.alerted or v.alerted): col = COL["viol"]
        elif (h.violating or v.violating): col = COL["warn"]
        else: col = COL["ok"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
        hs = "H?" if a["head"] is None else ("H+" if a["head"][0] == 1 else "H-")
        vs = "V?" if a["torso"] is None else ("V+" if a["torso"][0] == 3 else "V-")
        lab = f"ID{tid} {hs}{vs}" + (" Z" if tr.in_zone else "")
        tmax = max(h.t_active, v.t_active)
        if tmax > 0 and not (h.alerted or v.alerted): lab += f" {tmax:.1f}s"
        cv2.putText(frame, lab, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
        cv2.putText(frame, lab, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
    y = 30
    cv2.putText(frame, f"PPE monitor  t={idx/fps:6.1f}s  workers={len(tracked)}  alerts={len(eng.alerts)}", (15, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    for al in alerts_recent[-4:]:
        y += 50
        cv2.putText(frame, f"ALERT  ID{al['track_id']} {al['violation']}  @ {al['time_s']:.1f}s", (15, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
    return frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--video", required=True)
    ap.add_argument("--zone", required=True, help="json with normalised polygon 'zone': [[x,y],...]")
    ap.add_argument("--out", default="out.mp4"); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--duration", type=float, default=0); ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out_width", type=int, default=1280)
    ap.add_argument("--log", default=None, help="write alerts + per-worker records json here")
    ap.add_argument("--mot", default=None, help="write MOT-format person tracks here")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(3)), int(cap.get(4)); cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    zone = np.array(json.load(open(a.zone))["zone"], np.float32) * [W, H]
    p = Pipeline(a.weights, zone, fps, a.imgsz, a.conf)
    oh = int(H * a.out_width / W) // 2 * 2
    wr = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (a.out_width, oh)) if a.out else None
    n_max = int(a.duration * fps) if a.duration else 10 ** 9; idx = 0; recent = []; mot = []; tdec = 0; T0 = time.perf_counter()
    while idx < n_max:
        td = time.perf_counter(); ok, frame = cap.read(); tdec += time.perf_counter() - td
        if not ok: break
        r, tracked, new = p.step(frame, idx); recent += new
        for tid, box, _ in tracked: mot.append([idx + 1, tid, *box.tolist()])
        if wr: wr.write(cv2.resize(draw(frame, p.engine, r, tracked, recent, idx, fps), (a.out_width, oh)))
        idx += 1
    T = time.perf_counter() - T0
    stats = {"frames": idx, "fps_end_to_end_incl_render": round(idx / T, 2),
             "ms_per_frame": {"decode": round(1000 * tdec / idx, 2), **{k: round(1000 * v / idx, 2) for k, v in p.t.items()}},
             "fps_pipeline_no_render": round(idx / (tdec + sum(p.t.values())), 2)}
    print(json.dumps(stats))
    if a.log:
        json.dump({"stats": stats, "alerts": p.engine.alerts, "workers": p.engine.records()}, open(a.log, "w"), indent=1)
    if a.mot:
        with open(a.mot, "w") as f:
            for fr, tid, x1, y1, x2, y2 in mot: f.write(f"{fr},{tid},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},1,-1,-1,-1\n")
    if wr: wr.release()

if __name__ == "__main__": main()
