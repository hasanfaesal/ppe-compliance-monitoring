"""MOTA / IDF1 / ID switches with py-motmetrics, evaluated on the GT-annotated frames only."""
import sys, json, collections
import numpy as np
if not hasattr(np, "asfarray"): np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)  # motmetrics 1.4 + numpy 2
import motmetrics as mm
gt_f, pr_f = sys.argv[1], sys.argv[2]
def load(f):
    d = collections.defaultdict(list)
    for l in open(f):
        p = l.strip().split(",")
        if len(p) < 6: continue
        d[int(p[0])].append((int(p[1]), *map(float, p[2:6])))
    return d
gt, pr = load(gt_f), load(pr_f); acc = mm.MOTAccumulator(auto_id=False)
for fr in sorted(gt):
    g = gt[fr]; h = pr.get(fr, [])
    D = mm.distances.iou_matrix([x[1:] for x in g], [x[1:] for x in h], max_iou=0.5)
    acc.update([x[0] for x in g], [x[0] for x in h], D, frameid=fr)
mh = mm.metrics.create()
s = mh.compute(acc, metrics=["num_frames", "num_objects", "num_unique_objects", "mota", "motp", "idf1", "num_switches", "num_false_positives", "num_misses", "recall", "precision"], name="clip")
r = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)) for k, v in s.iloc[0].items()}
print(json.dumps(r, indent=1))
if len(sys.argv) > 3: json.dump(r, open(sys.argv[3], "w"), indent=1)
