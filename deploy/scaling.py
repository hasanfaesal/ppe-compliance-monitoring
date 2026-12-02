"""Scaling analysis: run 1, 2 and 4 independent pipeline processes (one per camera stream) at the same time and
report per-stream fps, total fps and total peak memory.
  python deploy/scaling.py --video clip_1080p.mp4 --out results/d2_scaling.json
"""
import argparse, json, subprocess, sys, os
ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--frames", type=int, default=450); ap.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
ap.add_argument("--out", default="results/d2_scaling.json"); a = ap.parse_args(); res = {}
for n in a.streams:
    procs = [subprocess.Popen([sys.executable, "deploy/bench_device.py", "--video", a.video, "--imgsz", str(a.imgsz), "--backend", "openvino",
                               "--frames", str(a.frames), "--start", str(5 * i), "--out", f"/tmp/scale_{n}_{i}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for i in range(n)]
    for p in procs: p.wait()
    js = [json.load(open(f"/tmp/scale_{n}_{i}.json")) for i in range(n)]
    res[n] = {"fps_per_stream": [j["fps_end_to_end"] for j in js], "fps_min_stream": min(j["fps_end_to_end"] for j in js),
              "fps_total": round(sum(j["fps_end_to_end"] for j in js), 1), "peak_rss_total_mb": sum(j["peak_rss_mb"] for j in js),
              "detect_ms_mean": round(sum(j["ms_per_frame"]["detect"] for j in js) / n, 1)}
    print(n, res[n], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
