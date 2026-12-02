"""Runs every deployment configuration that this laptop supports and writes one summary.
  OpenVINO INT8 / FP16 on the CPU, OpenVINO FP16 on the Intel integrated GPU (if present), ONNX Runtime FP32 fallback,
  at 640 px; plus OpenVINO INT8 at 960 px. Output: results/laptop/<host>_summary.md and *.json -> send this folder back.
The 1080p test clip (CC BY-SA 4.0, Wikimedia Commons) is downloaded once if no --video is given.
"""
import argparse, json, os, socket, subprocess, sys, urllib.request
from pathlib import Path
URL = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_21.webm"
ap = argparse.ArgumentParser(); ap.add_argument("--video", default=None); ap.add_argument("--frames", type=int, default=450)
ap.add_argument("--start", type=float, default=None, help="seconds into the clip (default 240 for the downloaded clip, 0 for --video)")
a = ap.parse_args(); root = Path(__file__).resolve().parents[1]; os.chdir(root)
vid = a.video
start = a.start if a.start is not None else (0 if a.video else 240)
if not vid:
    vid = "data/bf21.webm"
    if not os.path.exists(vid):
        print("downloading the 1080p test clip (109 MB) ..."); os.makedirs("data", exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "PPE-student-project/1.0 (hasan7faisal@gmail.com)"})
        with urllib.request.urlopen(req) as r, open(vid, "wb") as f: f.write(r.read())
out = Path("results/laptop"); out.mkdir(parents=True, exist_ok=True); host = socket.gethostname()
try:
    import openvino as ov; gpu = "GPU" in ov.Core().available_devices
except Exception: gpu = False
exp = "weights/export"; tmp = Path("weights/_bench"); tmp.mkdir(exist_ok=True)
def only(tag, sz):   # expose a single variant under the name bench_device.py looks for first
    d = tmp / f"{tag}_{sz}"; d.mkdir(exist_ok=True); src = Path(exp) / f"yolo11s_ppe_{sz}_{tag}"
    dst = d / (f"yolo11s_ppe_{sz}_int8_openvino_model" if "openvino" in tag else f"yolo11s_ppe_{sz}_fp32.onnx")
    if not dst.exists():
        try: os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())
        except OSError:
            import shutil; (shutil.copytree if src.is_dir() else shutil.copy)(src, dst)
    return str(d)
runs = [("ov_int8_cpu_640", "openvino", only("int8_openvino_model", 640), 640, "intel:cpu"),
        ("ov_fp16_cpu_640", "openvino", only("fp16_openvino_model", 640), 640, "intel:cpu"),
        ("ort_fp32_cpu_640", "ort", exp, 640, "cpu"),
        ("ov_int8_cpu_960", "openvino", only("int8_openvino_model", 960), 960, "intel:cpu")]
if gpu: runs.insert(2, ("ov_fp16_igpu_640", "openvino", only("fp16_openvino_model", 640), 640, "intel:gpu"))
rows = []
for name, be, e, sz, dev in runs:
    o = out / f"{host}_{name}"; print(f"== {name}", flush=True)
    r = subprocess.run([sys.executable, "deploy/bench_device.py", "--video", vid, "--start", str(start), "--frames", str(a.frames),
                        "--backend", be, "--exp", e, "--imgsz", str(sz), "--device", dev, "--out", str(o)], capture_output=True, text=True)
    if r.returncode or not Path(str(o) + ".json").exists(): print("  failed:", r.stderr[-400:]); rows.append(f"| {name} | failed | | | | |"); continue
    j = json.load(open(str(o) + ".json")); m = j["ms_per_frame"]
    rows.append(f"| {name} | {j['fps_end_to_end']} | {m['decode']} / {m['detect']} / {m['track']} / {m['logic']} | {j['peak_rss_mb']} | {j['cpu_percent_mean']} | {'yes' if j['target_10fps_cpu_met'] else 'no'} |")
    print("  ", rows[-1], flush=True)
md = [f"# Laptop benchmark - {host}", "", "| config | fps | ms decode/detect/track/logic | peak RAM MB | CPU % (100 = 1 core) | >=10 fps |", "|---|---|---|---|---|---|"] + rows
mach = json.load(open(next(out.glob(f"{host}_*.json"))))["machine"] if list(out.glob(f"{host}_*.json")) else {}
md += ["", "```", json.dumps(mach, indent=1), "```"]
(out / f"{host}_summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print(f"\nSend the folder {out} back.")
