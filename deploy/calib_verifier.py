"""Calibrate the CLIP head verifier on person boxes from the public VALIDATION split whose head item is labelled
helmet or no_helmet. Prints P(no_helmet) distributions and the threshold that keeps >= 95% of no_helmet heads."""
import glob, json, sys, numpy as np, cv2
sys.path.insert(0, "."); from ppe.verify import HeadVerifier, head_crop
src = sys.argv[1] if len(sys.argv) > 1 else "../d2/datasets/public/val"; v = HeadVerifier(); P = {1: [], 2: []}
for ip in sorted(glob.glob(src + "/images/*")):
    im = cv2.imread(ip); H, W = im.shape[:2]
    try: L = np.loadtxt(ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt", ndmin=2)
    except Exception: continue
    if L.size == 0: continue
    xyxy = np.c_[L[:, 0], (L[:, 1] - L[:, 3] / 2) * W, (L[:, 2] - L[:, 4] / 2) * H, (L[:, 1] + L[:, 3] / 2) * W, (L[:, 2] + L[:, 4] / 2) * H]
    for p in xyxy[xyxy[:, 0] == 0]:
        if p[4] - p[2] < 60: continue
        heads = [h for h in xyxy if h[0] in (1, 2) and p[1] <= (h[1] + h[3]) / 2 <= p[3] and p[2] - 0.1 * (p[4] - p[2]) <= (h[2] + h[4]) / 2 <= p[2] + 0.35 * (p[4] - p[2])]
        if len(heads) != 1: continue
        P[int(heads[0][0])].append(v.p_no_helmet(head_crop(im, p[1:])))
h, n = np.array(P[1]), np.array(P[2]); thr = float(np.quantile(n, 0.05))
res = {"n_helmet": len(h), "n_no_helmet": len(n), "thr_keep95_no_helmet": round(thr, 3),
       "helmet_rejected_at_thr": round(float((h < thr).mean()), 3), "no_helmet_kept_at_0.5": round(float((n >= 0.5).mean()), 3),
       "helmet_rejected_at_0.5": round(float((h < 0.5).mean()), 3)}
print(json.dumps(res)); import os; json.dump(res, open("results/d2_verifier_calib_%s.json" % os.environ.get("PPE_CLIP", "ViT-B-32"), "w"), indent=1)
