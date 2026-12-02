"""Turn results/metrics*.json + mot json into LaTeX tables (docs/tables.tex) and a trade-off chart."""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = json.load(open("results/metrics.json")); M960 = json.load(open("results/metrics_local960.json"))
mot = json.load(open("results/mot_metrics_yolo.json")); motd = json.load(open("results/mot_metrics_rtdetr.json"))
lab = {"stage1": "YOLO11s (public only)", "yolo11s": "YOLO11s", "rtdetr": "RT-DETR-L"}
def key(w): return "stage1" if "stage1" in w else ("rtdetr" if "detr" in w.lower() else "yolo11s")
f = lambda v: "--" if v is None else f"{v:.3f}"
L = []
L.append(r"\begin{table*}[t]\centering\caption{Detector comparison on the held-out test sets (imgsz 640, same NVIDIA L4, seed 0). R = recall at the max-F1 confidence. fps = batch-1 model fps (pre+inference+post), FP16 in brackets.}\label{tab:det}")
L.append(r"\resizebox{\textwidth}{!}{\begin{tabular}{l l c c c c c c c c c}\toprule")
L.append(r"Model & Test set & mAP@.5 & mAP@.5:.95 & R person & R helmet & R no\_helmet & R vest & R no\_vest & fps (FP16) & Params\\\midrule")
for w, R in M["models"].items():
    for ts in ["combined", "public", "local"]:
        r = R[ts]; pc = r["per_class"]; g = lambda c: pc[c]["R"] if c in pc else None
        sp = f'{R["speed_fp32"]["fps_pre+inf+post"]:.0f} ({R["speed_fp16"]["fps_pre+inf+post"]:.0f})' if ts == "combined" else ""
        pm = f'{R["params_M"]:.1f}M' if ts == "combined" else ""
        L.append(f'{lab[key(w)] if ts=="combined" else ""} & {ts} & {f(r["mAP50"])} & {f(r["mAP50_95"])} & {f(g("person"))} & {f(g("helmet"))} & {f(g("no_helmet"))} & {f(g("vest"))} & {f(g("no_vest"))} & {sp} & {pm}\\\\')
    L.append(r"\midrule")
L[-1] = r"\bottomrule\end{tabular}}\end{table*}"
L.append(r"\begin{table}[t]\centering\caption{Tracking on the labelled 15 s clip (bf21, 300--315 s, 90 GT frames, 352 boxes, 10 identities), ByteTrack on each detector.}\label{tab:mot}")
L.append(r"\begin{tabular}{l c c c c c}\toprule Detector & MOTA & IDF1 & ID sw. & FP & FN\\\midrule")
for n, m in [("YOLO11s", mot), ("RT-DETR-L", motd)]:
    L.append(f'{n} & {m["mota"]:.3f} & {m["idf1"]:.3f} & {int(m["num_switches"])} & {int(m["num_false_positives"])} & {int(m["num_misses"])}\\\\')
L.append(r"\bottomrule\end{tabular}\end{table}")
open("docs/tables.tex", "w").write("\n".join(L) + "\n")
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for w, R in M["models"].items():
    x = R["speed_fp32"]["fps_pre+inf+post"]; y = R["combined"]["mAP50"]
    ax.scatter(x, y, s=R["params_M"] * 6); ax.annotate(lab[key(w)], (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("fps on L4 (batch 1, FP32)"); ax.set_ylabel("mAP@0.5 (combined test)"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("docs/fig/tradeoff.pdf"); print(open("docs/tables.tex").read())
