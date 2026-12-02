"""Re-create the 113 full-resolution site frames from the two Wikimedia Commons videos.
File names encode <split>_<video>_<seconds>.jpg, e.g. test_bf21_0240.0.jpg = bf21 at t=240.0 s."""
import subprocess, numpy as np, os, urllib.request
URL = {"bf21": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_21.webm",
       "bf13": "https://upload.wikimedia.org/wikipedia/commons/f/f4/Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_13.webm"}
jobs = [("bf21", t, "train") for t in np.arange(1, 17, 2)] + [("bf21", t, "train") for t in np.arange(32, 72, 2.5)] \
     + [("bf21", t, "train") for t in np.arange(192, 236, 2)] + [("bf13", t, "train") for t in np.arange(10, 60, 5)] \
     + [("bf13", t, "train") for t in np.arange(90, 180, 6)] + [("bf21", t, "test") for t in np.arange(240, 332, 2.2)]
os.makedirs("data/video", exist_ok=True); os.makedirs("data/local_site_subset/images_full", exist_ok=True)
for v, u in URL.items():
    p = f"data/video/{v}.webm"
    if not os.path.exists(p):
        req = urllib.request.Request(u, headers={"User-Agent": "ppe-ccp-student-project/1.0"})
        open(p, "wb").write(urllib.request.urlopen(req).read())
for v, t, s in jobs:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", f"data/video/{v}.webm", "-frames:v", "1", "-q:v", "2",
                    f"data/local_site_subset/images_full/{s}_{v}_{t:06.1f}.jpg"], check=True)
print(len(jobs), "frames")
