"""One-command deployment benchmark for the PPE pipeline on THIS computer.

  python deploy/bench_device.py --video site_1080p.mp4            (auto: OpenVINO INT8 -> FP16 -> FP32 -> ONNX Runtime)
  python deploy/bench_device.py --video v.mp4 --backend ort       (force the ONNX Runtime fallback)
  python deploy/bench_device.py --video v.mp4 --device intel:gpu  (OpenVINO on the Intel integrated GPU)

Runs the full pipeline (decode -> detect -> ByteTrack -> association -> violation logic) on one 1080p stream and writes
bench_<host>.json + bench_<host>.md with fps, per-stage latency, peak memory and CPU use, plus the machine description.
"""
import argparse, json, os, platform, socket, sys, threading, time
from pathlib import Path
import numpy as np, cv2, psutil
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe.pipeline import Pipeline
from ppe.violation import ViolationEngine, Cfg

def find_model(exp, stem, imgsz, backend):
    order = {"auto": ["int8_openvino_model", "fp16_openvino_model", "fp32_openvino_model", "fp32.onnx"],
             "openvino": ["int8_openvino_model", "fp16_openvino_model", "fp32_openvino_model"], "ort": ["fp32.onnx"]}[backend]
    for tag in order:
        p = Path(exp) / f"{stem}_{imgsz}_{tag}"
        if not p.exists(): continue
        if tag.endswith("openvino_model"):
            try: import openvino  # noqa
            except Exception as e: print("OpenVINO not usable:", e); continue
        else:
            try: import onnxruntime  # noqa
            except Exception as e: print("ONNX Runtime not usable:", e); continue
        return str(p), tag
    sys.exit(f"no usable model for backend={backend} in {exp}")

def machine():
    info = {"host": socket.gethostname(), "os": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor() or "", "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"): info["cpu"] = l.split(":", 1)[1].strip(); break
    except OSError: pass
    try:
        import openvino as ov; c = ov.Core()
        info["openvino"] = ov.__version__; info["ov_devices"] = {d: c.get_property(d, "FULL_DEVICE_NAME") for d in c.available_devices}
    except Exception: pass
    try: import onnxruntime as ort; info["onnxruntime"] = ort.__version__
    except Exception: pass
    return info

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--zone", default="configs/zone_bf21_slab.json")
    ap.add_argument("--exp", default="weights/export"); ap.add_argument("--stem", default="yolo11s_ppe")
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--backend", default="auto", choices=["auto", "openvino", "ort"])
    ap.add_argument("--device", default="intel:cpu", help="OpenVINO device: intel:cpu | intel:gpu (ignored for ort)")
    ap.add_argument("--frames", type=int, default=600); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--threads", type=int, default=0, help="limit CPU threads (0 = all)")
    ap.add_argument("--out", default=None); a = ap.parse_args()
    if a.threads: os.environ["OMP_NUM_THREADS"] = str(a.threads); cv2.setNumThreads(a.threads)
    model, tag = find_model(a.exp, a.stem, a.imgsz, a.backend)
    dev = a.device if tag.endswith("openvino_model") else "cpu"
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(3)), int(cap.get(4)); cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    zone = np.array(json.load(open(a.zone))["zone"], np.float32) * [W, H]
    proc = psutil.Process(); peak = [proc.memory_info().rss]; cpu = []; stop = [False]
    def mon():
        proc.cpu_percent(None)
        while not stop[0]:
            time.sleep(0.5); peak[0] = max(peak[0], proc.memory_info().rss); cpu.append(proc.cpu_percent(None))
    threading.Thread(target=mon, daemon=True).start()
    p = Pipeline(model, zone, fps, a.imgsz, 0.25, device=dev)
    ok, fr = cap.read()
    for _ in range(10): p.step(fr, 0)  # warm-up (not timed)
    p.t = {k: 0 for k in p.t}; p.n = 0; p.tracker.reset(); p.engine = ViolationEngine(zone, Cfg(fps=fps))
    tdec = 0; n = 0; T0 = time.perf_counter(); lat = []
    while n < a.frames:
        t = time.perf_counter(); ok, frame = cap.read(); td = time.perf_counter() - t
        if not ok: break
        tdec += td; s = time.perf_counter(); p.step(frame, n); lat.append(td + time.perf_counter() - s); n += 1
    T = time.perf_counter() - T0; stop[0] = True; time.sleep(0.6)
    if n == 0: sys.exit(f"no frames read from {a.video} at --start {a.start}s (clip too short?)")
    ms = {"decode": 1000 * tdec / n, **{k: 1000 * v / n for k, v in p.t.items()}}
    res = {"machine": machine(), "model": model, "backend": "OpenVINO" if tag.endswith("openvino_model") else "ONNX Runtime",
           "precision": tag.split("_")[0].upper(), "device": dev, "imgsz": a.imgsz, "video": f"{W}x{H} @ {fps:.2f} fps",
           "frames": n, "fps_end_to_end": round(n / T, 2), "ms_per_frame": {k: round(v, 2) for k, v in ms.items()},
           "latency_p50_ms": round(1000 * float(np.percentile(lat, 50)), 1), "latency_p95_ms": round(1000 * float(np.percentile(lat, 95)), 1),
           "peak_rss_mb": round(peak[0] / 2**20), "cpu_percent_mean": round(float(np.mean(cpu)) if cpu else -1, 1),
           "cpu_percent_of_machine": round(float(np.mean(cpu)) / psutil.cpu_count() if cpu else -1, 1),
           "target_10fps_cpu_met": n / T >= 10}
    out = a.out or f"bench_{socket.gethostname()}_{a.backend}_{a.imgsz}"
    json.dump(res, open(out + ".json", "w"), indent=1)
    md = [f"# PPE pipeline benchmark - {res['machine']['cpu']}", "", "| item | value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in res.items() if k not in ("machine", "ms_per_frame")]
    md += [f"| ms {k} | {v} |" for k, v in res["ms_per_frame"].items()] + ["", "```", json.dumps(res["machine"], indent=1), "```"]
    open(out + ".md", "w").write("\n".join(md) + "\n"); print("\n".join(md)); print("saved", out + ".json")

if __name__ == "__main__": main()
