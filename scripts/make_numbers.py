"""Write docs/numbers.tex (LaTeX macros with the measured numbers used in the tech note) from results/*.json."""
import json, glob, collections
M = json.load(open("results/metrics.json"))["models"]; M960 = json.load(open("results/metrics_local960.json"))["models"]
mot = {k: json.load(open(f"results/mot_metrics_{k}.json")) for k in ("yolo", "rtdetr")}
log = json.load(open("results/mot_pred_yolo_log.json"))["stats"]
def pick(s): return next(v for k, v in M.items() if s(k))
Y = pick(lambda k: "ppe" in k and "detr" not in k); D = pick(lambda k: "detr" in k); S = pick(lambda k: "stage1" in k)
Y9 = next(v for k, v in M960.items() if "detr" not in k); D9 = next(v for k, v in M960.items() if "detr" in k)
R = lambda r, ts, c: r[ts]["per_class"].get(c, {}).get("R")
cnt = collections.Counter(); nimg = 0
for f in glob.glob("data/local_site_subset/labels/*.txt"):
    nimg += 1
    for l in open(f):
        if l.strip(): cnt[int(l.split()[0])] += 1
names = ["person", "helmet", "no\\_helmet", "vest", "no\\_vest"]
local = f"{nimg} frames with " + ", ".join(f"{cnt[i]:,} {n}" for i, n in enumerate(names)) + " boxes"
best = "yolo" if Y["combined"]["mAP50"] >= D["combined"]["mAP50"] - 0.01 else "rtdetr"
f3 = lambda v: "--" if v is None else f"{v:.3f}"
def ok(v, t): return v is not None and v >= t
pr_c, nh_c = R(Y, "combined", "person"), R(Y, "combined", "no_helmet")
pr_l = R(Y, "local", "person"); pr_l9 = R(Y9, "local", "person")
ms = log["ms_per_frame"]
macros = {
 "localcounts": local,
 "stagetimes": f"decode {ms['decode']:.1f}\\,ms, detect {ms['detect']:.1f}\\,ms, track {ms['track']:.1f}\\,ms, logic {ms['logic']:.1f}\\,ms ({log['fps_pipeline_no_render']:.0f}\\,fps without rendering)",
}
for tag, r, r9 in (("Y", Y, Y9), ("D", D, D9)):
    for ts in ("combined", "public", "local"):
        T = tag + ts.capitalize()
        macros[f"map{T}"] = f3(r[ts]["mAP50"]); macros[f"mapp{T}"] = f3(r[ts]["mAP50_95"])
        macros[f"rp{T}"] = f3(R(r, ts, "person")); macros[f"rnh{T}"] = f3(R(r, ts, "no_helmet"))
    macros[f"fps{tag}"] = f'{r["speed_fp32"]["fps_pre+inf+post"]:.0f}'; macros[f"fpsh{tag}"] = f'{r["speed_fp16"]["fps_pre+inf+post"]:.0f}'
    macros[f"rpLocalNine{tag}"] = f3(R(r9, "local", "person")); macros[f"mapLocalNine{tag}"] = f3(r9["local"]["mAP50"])
for k in ("yolo", "rtdetr"):
    t = "Y" if k == "yolo" else "D"; m = mot[k]
    macros[f"mota{t}"] = f"{m['mota']:.3f}"; macros[f"idfone{t}"] = f"{m['idf1']:.3f}"; macros[f"idsw{t}"] = str(int(m["num_switches"]))
macros["mapS"] = f3(S["combined"]["mAP50"]); macros["mapSLocal"] = f3(S["local"]["mAP50"]); macros["rpSLocal"] = f3(R(S, "local", "person"))
macros["accPerson"] = "met" if ok(pr_c, .90) else "not met"; macros["accNoHelmet"] = "met" if ok(nh_c, .85) else "not met"
open("docs/numbers_auto.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
print(json.dumps(macros, indent=1)); print("best", best)
# operating-point table (recall/precision at fixed confidences, from results/operating_points.json, CPU val at 640)
op = json.load(open("results/operating_points.json")); T = []
T.append(r"\begin{table}[t]\centering\caption{Recall (precision) at fixed confidence thresholds, imgsz 640, CPU evaluation of the same weights. Acceptance: person $R\ge0.90$, no\_helmet $R\ge0.85$.}\label{tab:op}")
T.append(r"\setlength{\tabcolsep}{3pt}\begin{tabular}{l l c c c}\toprule Model & Test & conf & R person & R no\_helmet\\\midrule")
for w, lab_ in (("weights/yolo11s_ppe.pt", "YOLO11s"), ("weights/rtdetr_l_ppe.pt", "RT-DETR-L")):
    for ds in ("combined", "local"):
        for c in ("0.25", "0.05"):
            v = op[f"{w}|{ds}|{float(c)}"]; p = v.get("person"); nh = v.get("no_helmet")
            fm = lambda t: "--" if t is None else (("\\textbf{%.3f}" if (t[0] >= .90 if t is p else t[0] >= .85) else "%.3f") % t[0]) + f" ({t[1]:.2f})"
            T.append(f"{lab_ if (ds=='combined' and c=='0.25') else ''} & {ds if c=='0.25' else ''} & {c} & {fm(p)} & {fm(nh)}\\\\")
    T.append(r"\midrule")
T[-1] = r"\bottomrule\end{tabular}\end{table}"
open("docs/tables_op.tex", "w").write("\n".join(T) + "\n")
