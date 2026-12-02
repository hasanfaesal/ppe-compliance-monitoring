"""Box-overlap PPE-to-person association.

For every PPE box p and person box P we compute
    containment(p, P) = area(p ∩ P) / area(p)            (how much of the item lies inside the person)
and a body-region prior: a head item (helmet / no_helmet) must have its centre in the top
HEAD_BAND of the person box, a torso item (vest / no_vest) between TORSO_BAND.  Inside the
allowed band we also penalise horizontal offset from the person's vertical axis.

    score = containment * (1 - |cx_p - cx_P| / w_P)        if the centre is in the band, else 0

Overlapping workers: an item that lies inside two person boxes gets a higher score for the
person whose head/torso band it actually sits in and whose axis it is closest to, so a helmet
of a worker standing in front is not given to the worker behind.  Assignment is one-to-one per
body slot (one head item, one torso item per person), solved with the Hungarian algorithm on
the score matrix, and pairs with score < MIN_SCORE are rejected (item left unassigned).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import HELMET, NO_HELMET, VEST, NO_VEST

HEAD_BAND = (-0.10, 0.35)   # fraction of person height (negative: helmet may stick out above the box)
TORSO_BAND = (0.15, 0.80)
MIN_SCORE = 0.25

def _inter(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

def score_matrix(items, persons, band):
    """items, persons: (N,4)/(M,4) xyxy arrays. Returns (N,M) association scores."""
    if len(items) == 0 or len(persons) == 0: return np.zeros((len(items), len(persons)))
    area = np.maximum((items[:, 2] - items[:, 0]) * (items[:, 3] - items[:, 1]), 1e-6)
    # allow the head item to stick out of the top of the person box: expand persons upwards
    P = persons.copy(); ph = P[:, 3] - P[:, 1]; P[:, 1] -= 0.10 * ph
    cont = _inter(items, P) / area[:, None]
    cx = (items[:, 0] + items[:, 2]) / 2; cy = (items[:, 1] + items[:, 3]) / 2
    pw = np.maximum(persons[:, 2] - persons[:, 0], 1e-6); pcx = (persons[:, 0] + persons[:, 2]) / 2
    rel_y = (cy[:, None] - persons[None, :, 1]) / np.maximum(ph[None, :], 1e-6)
    in_band = (rel_y >= band[0]) & (rel_y <= band[1])
    axis = np.clip(1 - np.abs(cx[:, None] - pcx[None, :]) / pw[None, :], 0, 1)
    return cont * axis * in_band

def associate(persons, ppe_boxes, ppe_cls, ppe_conf):
    """Return per-person dict {'head': (cls, conf) or None, 'torso': (cls, conf) or None}."""
    out = [{"head": None, "torso": None} for _ in range(len(persons))]
    for slot, classes, band in [("head", (HELMET, NO_HELMET), HEAD_BAND), ("torso", (VEST, NO_VEST), TORSO_BAND)]:
        m = np.isin(ppe_cls, classes)
        if not m.any() or len(persons) == 0: continue
        it, ic, cf = ppe_boxes[m], ppe_cls[m], ppe_conf[m]
        S = score_matrix(it, persons, band) * cf[:, None]
        r, c = linear_sum_assignment(-S)
        for i, j in zip(r, c):
            if S[i, j] >= MIN_SCORE * cf[i]: out[j][slot] = (int(ic[i]), float(cf[i]))
    return out
