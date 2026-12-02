"""Compose the training split with repeat-factor sampling (LVIS-style) to fix class imbalance.

r(c) = max(1, sqrt(t / f(c))) where f(c) = fraction of training images containing class c.
Each image is repeated round(max_c r(c)) times (hard links, so no extra disk).
Local (site) frames get an extra fixed weight because they match the deployment domain.
"""
import os, glob, math, argparse, collections, json
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcs", nargs="+", required=True, help="dirs with images/ labels/ to merge as train")
    ap.add_argument("--local", default=None, help="local train dir (images/labels)")
    ap.add_argument("--local_weight", type=int, default=3)
    ap.add_argument("--out", required=True); ap.add_argument("--t", type=float, default=0.15)
    a = ap.parse_args()
    items = []
    for s in a.srcs: items += [(p, False) for p in glob.glob(f"{s}/images/*.jpg")]
    if a.local: items += [(p, True) for p in glob.glob(f"{a.local}/images/*.jpg")]
    lab = lambda p: p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    cls = {}
    for p, _ in items:
        cls[p] = {int(l.split()[0]) for l in open(lab(p))} if os.path.exists(lab(p)) else set()
    N = len(items); f = collections.Counter(c for p, _ in items for c in cls[p])
    r = {c: max(1.0, math.sqrt(a.t / (f[c] / N))) for c in range(5)}
    os.makedirs(f"{a.out}/images", exist_ok=True); os.makedirs(f"{a.out}/labels", exist_ok=True)
    tot = collections.Counter(); n_out = 0
    for p, is_local in items:
        rep = round(max([r[c] for c in cls[p]] or [1.0])) * (a.local_weight if is_local else 1)
        stem = os.path.splitext(os.path.basename(p))[0]
        for k in range(rep):
            q = f"{a.out}/images/{stem}_r{k}.jpg"
            if not os.path.exists(q): os.link(p, q)
            lines = open(lab(p)).read() if os.path.exists(lab(p)) else ""
            open(f"{a.out}/labels/{stem}_r{k}.txt", "w").write(lines)
            for l in lines.splitlines(): tot[NAMES[int(l.split()[0])]] += 1
            n_out += 1
    rep = {"images_in": N, "images_out": n_out, "image_freq": {NAMES[c]: f[c] / N for c in range(5)},
           "repeat_factor": {NAMES[c]: round(r[c], 3) for c in range(5)}, "instances_after": dict(tot)}
    print(json.dumps(rep, indent=1)); json.dump(rep, open(f"{a.out}/../rfs_report_{os.path.basename(a.out)}.json", "w"), indent=1)

if __name__ == "__main__": main()
