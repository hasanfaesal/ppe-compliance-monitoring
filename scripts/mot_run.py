"""Run the full pipeline tracker on the labelled MOT clip and write MOT-format tracks for mot_eval.py."""
import sys, subprocess
w, video, out = sys.argv[1], sys.argv[2], sys.argv[3]
subprocess.run([sys.executable, "-m", "ppe.pipeline", "--weights", w, "--video", video, "--zone", "configs/zone_bf21_slab.json",
                "--start", "300", "--duration", "15", "--out", "", "--mot", out, "--log", out.replace(".txt", "_log.json")], check=True)
