"""Temporal smoothing + danger-zone violation logic with one alert per worker per event."""
import numpy as np, cv2
from dataclasses import dataclass, field

@dataclass
class Cfg:
    fps: float = 25.0
    min_duration_s: float = 3.0       # violation must persist this long inside the zone
    gap_tolerance_s: float = 0.6      # short dropouts (missed detections) do not reset the timer
    end_after_s: float = 1.5          # event closes after this long compliant / out of zone
    ema_alpha: float = 0.25           # EMA weight of the newest observation
    on_thr: float = -0.30             # smoothed score below -> violating (hysteresis)
    off_thr: float = 0.10             # smoothed score above -> compliant again

@dataclass
class SlotState:
    s: float = 0.0                    # smoothed evidence in [-1, 1]; +1 wearing, -1 missing
    violating: bool = False
    t_active: float = 0.0             # accumulated violation time inside zone
    t_gap: float = 0.0
    t_clear: float = 0.0
    alerted: bool = False

@dataclass
class Track:
    tid: int
    first: int
    last: int = 0
    in_zone: bool = False
    slots: dict = field(default_factory=lambda: {"helmet": SlotState(), "vest": SlotState()})
    n_frames: int = 0
    obs: dict = field(default_factory=lambda: {"helmet": [0, 0, 0], "vest": [0, 0, 0]})  # wear, missing, unknown

class ViolationEngine:
    def __init__(self, zone_xy, cfg=Cfg()):
        self.zone = np.asarray(zone_xy, np.float32).reshape(-1, 1, 2); self.cfg = cfg
        self.tracks = {}; self.alerts = []

    def in_zone(self, box):
        foot = (float((box[0] + box[2]) / 2), float(box[3]))          # ground contact point
        return cv2.pointPolygonTest(self.zone, foot, False) >= 0

    def update(self, frame_idx, tracked):
        """tracked: list of (tid, box_xyxy, assoc) where assoc from association.associate."""
        dt = 1.0 / self.cfg.fps; c = self.cfg; new_alerts = []
        for tid, box, a in tracked:
            tr = self.tracks.setdefault(tid, Track(tid, frame_idx))
            tr.last = frame_idx; tr.n_frames += 1; tr.in_zone = self.in_zone(box)
            for name, slot_key, good in [("helmet", "head", 1), ("vest", "torso", 3)]:
                st = tr.slots[name]; item = a[slot_key]
                if item is None: o = None; tr.obs[name][2] += 1
                else:
                    o = 1.0 if item[0] == good else -1.0
                    tr.obs[name][0 if o > 0 else 1] += 1
                if o is not None: st.s = (1 - c.ema_alpha) * st.s + c.ema_alpha * o * min(1.0, item[1] / 0.5)
                if not st.violating and st.s < c.on_thr: st.violating = True
                elif st.violating and st.s > c.off_thr: st.violating = False
                cond = st.violating and tr.in_zone
                if cond:
                    st.t_active += dt; st.t_gap = 0.0; st.t_clear = 0.0
                    if st.t_active >= c.min_duration_s and not st.alerted:
                        st.alerted = True
                        al = {"frame": frame_idx, "time_s": round(frame_idx / c.fps, 2), "track_id": int(tid),
                              "violation": "no_" + name, "duration_s": round(st.t_active, 2),
                              "box": [round(float(v), 1) for v in box]}
                        self.alerts.append(al); new_alerts.append(al)
                else:
                    st.t_gap += dt; st.t_clear += dt
                    if st.t_gap > c.gap_tolerance_s and not st.alerted: st.t_active = 0.0
                    if st.t_clear > c.end_after_s: st.t_active = 0.0; st.alerted = False  # event closed
        # tracks not seen this frame: advance their clocks so stale events close
        seen = {t for t, _, _ in tracked}
        for tid, tr in self.tracks.items():
            if tid in seen: continue
            for st in tr.slots.values():
                st.t_gap += dt; st.t_clear += dt
                if st.t_gap > c.gap_tolerance_s and not st.alerted: st.t_active = 0.0
                if st.t_clear > c.end_after_s: st.t_active = 0.0; st.alerted = False
        return new_alerts

    def records(self):
        rec = []
        for tid, tr in sorted(self.tracks.items()):
            r = {"track_id": int(tid), "first_frame": tr.first, "last_frame": tr.last, "frames": tr.n_frames}
            for k in ("helmet", "vest"):
                w, m, u = tr.obs[k]; n = max(w + m, 1)
                r[f"{k}_worn_frac"] = round(w / n, 3); r[f"{k}_unknown_frac"] = round(u / max(tr.n_frames, 1), 3)
            r["alerts"] = [a["violation"] for a in self.alerts if a["track_id"] == tid]
            rec.append(r)
        return rec
