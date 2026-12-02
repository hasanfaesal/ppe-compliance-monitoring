"""Figures + LaTeX tables for the final report (Deliverable 2) from results/d2_*.json and results/bench/*.json."""
import json, glob, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
O = "docs/d2"; os.makedirs(O + "/fig", exist_ok=True)
V = json.load(open("results/d2_variants.json")); S = json.load(open("results/d2_speed.json")) if os.path.exists("results/d2_speed.json") else {}
f3 = lambda x: "--" if x is None else f"{x:.3f}"
# --- optimisation table
base = V["PyTorch FP32 @640"]; L = [r"\begin{table}[t]\centering\caption{Optimisation of YOLO11s on the remote PC (CPU). Accuracy on the combined held-out test set, recall at conf 0.25; latency = model pre+inference+post per image (batch 1, all 8 vCPUs). $\Delta$ = change of no\_helmet recall in points vs.\ PyTorch FP32 at 640.}\label{tab:opt}",
     r"\setlength{\tabcolsep}{2.5pt}\resizebox{\columnwidth}{!}{\begin{tabular}{l c c c c c c c}\toprule Variant & px & mAP@.5 & R pers. & R no\_h. & $\Delta$ & ms & MB\\\midrule"]
for k, v in V.items():
    name, sz = k.split(" @"); c = v["combined"]; nh = c["R_at_0.25"].get("no_helmet"); d = 100 * (nh - base["combined"]["R_at_0.25"]["no_helmet"])
    ms = S.get(k, {}).get("ms_total", v.get("ms_total"))
    L.append(f"{name} & {sz} & {c['mAP50']:.3f} & {f3(c['R_at_0.25'].get('person'))} & {f3(nh)} & {d:+.1f} & {ms:.1f} & {v['size_mb']:.1f}\\\\")
    if k == "OpenVINO INT8 @640": L.append(r"\midrule")
L.append(r"\bottomrule\end{tabular}}\end{table}"); open(O + "/tab_opt.tex", "w").write("\n".join(L) + "\n")
# --- pipeline benchmark table + latency figure
B = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob("results/bench/box_*.json"))}
lab = {"box_openvino_640_t0": "OV INT8 640, 8 vCPU", "box_openvino_640_t0_fp16": "OV FP16 640, 8 vCPU", "box_openvino_640_t0_fp32": "OV FP32 640, 8 vCPU",
       "box_openvino_960_t0": "OV INT8 960, 8 vCPU", "box_ort_640_t0": "ORT FP32 640, 8 vCPU", "box_openvino_640_t4": "OV INT8 640, 4 vCPU",
       "box_ort_640_t4": "ORT FP32 640, 4 vCPU", "box_openvino_960_t4": "OV INT8 960, 4 vCPU", "box_openvino_640_t2": "OV INT8 640, 2 vCPU"}
order = [k for k in lab if k in B]
L = [r"\begin{table}[t]\centering\caption{End-to-end pipeline on one 1080p stream (bf21, 600 frames) on the remote PC. ms per frame per stage; CPU in \% of one vCPU; RSS = peak resident memory of the whole process.}\label{tab:bench}",
     r"\setlength{\tabcolsep}{2pt}\resizebox{\columnwidth}{!}{\begin{tabular}{l c c c c c c c c}\toprule Config & fps & dec. & det. & track & logic & p95 & CPU\% & RSS MB\\\midrule"]
for k in order:
    b = B[k]; m = b["ms_per_frame"]
    L.append(f"{lab[k]} & \\textbf{{{b['fps_end_to_end']:.1f}}} & {m['decode']:.1f} & {m['detect']:.1f} & {m['track']:.1f} & {m['logic']:.1f} & {b['latency_p95_ms']:.0f} & {b['cpu_percent_mean']:.0f} & {b['peak_rss_mb']}\\\\")
L.append(r"\bottomrule\end{tabular}}\end{table}"); open(O + "/tab_bench.tex", "w").write("\n".join(L) + "\n")
fig, ax = plt.subplots(figsize=(3.5, 2.5)); y = np.arange(len(order)); left = np.zeros(len(order))
for st, col in zip(["decode", "detect", "track", "logic"], ["#8da0cb", "#fc8d62", "#66c2a5", "#e78ac3"]):
    w = np.array([B[k]["ms_per_frame"][st] for k in order]); ax.barh(y, w, left=left, color=col, label=st); left += w
ax.axvline(100, color="k", ls="--", lw=0.8); ax.text(101, len(order) - 0.6, "10 fps", fontsize=6)
ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in order], fontsize=6); ax.invert_yaxis(); ax.set_xlabel("ms per 1080p frame", fontsize=7)
ax.tick_params(axis="x", labelsize=6); ax.legend(fontsize=6, ncol=4, loc="lower right"); plt.tight_layout(); plt.savefig(O + "/fig/latency.pdf"); plt.close()
# --- robustness
R = json.load(open("results/d2_robustness.json")); C = R["conditions"]; F = R["fixes"]
L = [r"\begin{table}[t]\centering\caption{Robustness of the deployed model (OpenVINO INT8, 640) on degraded copies of the combined test set. Recall at conf 0.25. ``+fix'' = pre-processing applied before the detector.}\label{tab:rob}",
     r"\setlength{\tabcolsep}{3pt}\resizebox{\columnwidth}{!}{\begin{tabular}{l c c c c c}\toprule Condition & mAP@.5 & R person & R helmet & R no\_helmet & R vest\\\midrule"]
for k in ["clean", "low_light", "motion_blur", "noise"]:
    r = C[k]["R_at_0.25"]; L.append(f"{k.replace('_', ' ')} & {C[k]['mAP50']:.3f} & {f3(r.get('person'))} & {f3(r.get('helmet'))} & {f3(r.get('no_helmet'))} & {f3(r.get('vest'))}\\\\")
    if k in F:
        r = F[k]["R_at_0.25"]; L.append(f"\\quad + {F[k]['method']} & {F[k]['mAP50']:.3f} & {f3(r.get('person'))} & {f3(r.get('helmet'))} & {f3(r.get('no_helmet'))} & {f3(r.get('vest'))}\\\\")
L.append(r"\bottomrule\end{tabular}}\end{table}"); open(O + "/tab_rob.tex", "w").write("\n".join(L) + "\n")
fig, ax = plt.subplots(figsize=(3.4, 2.0)); ks = ["clean", "low_light", "motion_blur", "noise"]; x = np.arange(4)
for j, (cls, off) in enumerate([("person", -0.2), ("no_helmet", 0.2)]):
    ax.bar(x + off, [C[k]["R_at_0.25"].get(cls, 0) for k in ks], 0.38, label=f"{cls}", color=["#4c72b0", "#dd8452"][j])
    ax.scatter(x[1:] + off, [F[k]["R_at_0.25"].get(cls, 0) for k in ks[1:]], marker="^", color="k", s=14, zorder=3, label="with fix" if j == 0 else None)
ax.axhline(0.90, color="#4c72b0", ls=":", lw=0.8); ax.axhline(0.85, color="#dd8452", ls=":", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([k.replace("_", " ") for k in ks], fontsize=7); ax.set_ylim(0.4, 1); ax.set_ylabel("recall @0.25", fontsize=7)
ax.tick_params(labelsize=6); ax.legend(fontsize=6, ncol=3, loc="lower left"); plt.tight_layout(); plt.savefig(O + "/fig/robustness.pdf"); plt.close()
# --- scaling
if os.path.exists("results/d2_scaling.json"):
    Sc = json.load(open("results/d2_scaling.json")); n = sorted(Sc, key=int)
    fig, ax = plt.subplots(figsize=(3.4, 2.0)); ax2 = ax.twinx()
    ax.plot([int(i) for i in n], [Sc[i]["fps_min_stream"] for i in n], "o-", label="fps per stream (min)")
    ax.plot([int(i) for i in n], [Sc[i]["fps_total"] for i in n], "s-", label="total fps")
    ax2.plot([int(i) for i in n], [Sc[i]["peak_rss_total_mb"] / 1024 for i in n], "^--", color="gray", label="RAM (GB)")
    ax.axhline(10, color="r", ls=":", lw=0.8); ax.set_xlabel("concurrent 1080p streams", fontsize=7); ax.set_ylabel("fps", fontsize=7); ax2.set_ylabel("peak RAM (GB)", fontsize=7)
    ax.set_xticks([int(i) for i in n]); ax.tick_params(labelsize=6); ax2.tick_params(labelsize=6); ax.legend(fontsize=6, loc="upper center"); ax2.legend(fontsize=6, loc="center right")
    plt.tight_layout(); plt.savefig(O + "/fig/scaling.pdf"); plt.close()
print("ok")
