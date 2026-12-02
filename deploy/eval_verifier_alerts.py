"""Apply the head verifier to every recorded no_helmet alert (frame at alert time, alert box) and compare with the manual
review labels. Equivalent to running run_site.py --verify, because a suppressed alert is simply dropped."""
import json, sys, cv2, numpy as np
sys.path.insert(0, "."); from ppe.verify import HeadVerifier, head_crop
store, labf, thr = sys.argv[1], sys.argv[2], float(sys.argv[3]); v = HeadVerifier(thr=thr)
R = [json.loads(l) for l in open(store + "/alerts.jsonl")]; lab = json.load(open(labf))["labels"]; out = []
for i, r in enumerate(R):
    cap = cv2.VideoCapture(f"{sys.argv[4]}/{r['camera']}.webm"); cap.set(cv2.CAP_PROP_POS_MSEC, r["video_time_s"] * 1000); ok, f = cap.read()
    if "box_norm" in r: b = np.array(r["box_norm"]) * [f.shape[1], f.shape[0], f.shape[1], f.shape[0]]
    else:
        s = cv2.imread(store + "/snapshots/" + r["snapshot"]); m = (s[..., 2] > 200) & (s[..., 1] < 40) & (s[..., 0] < 40); ys, xs = np.nonzero(m)
        sc = f.shape[1] / s.shape[1]; b = np.array([xs.min(), ys.min(), xs.max(), ys.max()]) * sc
    p = v.p_no_helmet(head_crop(f, b)); out.append({"i": i, "camera": r["camera"], "t": r["video_time_s"], "label": lab[i], "p_no_helmet": round(p, 3), "kept": p >= thr})
hours = float(sys.argv[5]); T = [o for o in out if o["label"] == "T"]; F = [o for o in out if o["label"] == "F"]
res = {"threshold": thr, "hours": hours, "alerts_before": len(out), "true_before": len(T), "false_before": len(F),
       "fa_per_hour_before": round(len(F) / hours, 2), "true_kept": sum(o["kept"] for o in T), "false_kept": sum(o["kept"] for o in F),
       "fa_per_hour_after": round(sum(o["kept"] for o in F) / hours, 2), "alerts": out}
print({k: v_ for k, v_ in res.items() if k != "alerts"}); json.dump(res, open("results/d2_false_alarms.json", "w"), indent=1)
