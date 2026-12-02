"""docs/d2/fig/training.pdf: validation mAP per epoch for YOLO11s (25 ep) and RT-DETR-L (epoch 1 on L4 + 24 on A100)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def rd(f): d = pd.read_csv(f); d.columns = [c.strip() for c in d.columns]; return d
y = rd("results/train_yolo11s.csv"); r1 = rd("results/train_rtdetr_l_epoch1.csv").head(1); r2 = rd("results/train_rtdetr_l_a100_24ep.csv")
r = pd.concat([r1, r2.assign(epoch=r2.epoch + 1)])
fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
for a, m, t in [(ax[0], "metrics/mAP50(B)", "val mAP@0.5"), (ax[1], "metrics/mAP50-95(B)", "val mAP@0.5:0.95")]:
    a.plot(y.epoch, y[m], "o-", ms=3, label="YOLO11s (L4, batch 16)"); a.plot(r.epoch, r[m], "s-", ms=3, label="RT-DETR-L (ep 1 L4, ep 2-25 A100, batch 32)")
    a.axvline(1.5, color="gray", ls=":", lw=1); a.set_xlabel("epoch"); a.set_ylabel(t); a.grid(alpha=.3)
ax[0].legend(fontsize=7, loc="lower right"); plt.tight_layout(); plt.savefig("docs/d2/fig/training.pdf")
print(y[["metrics/mAP50(B)", "metrics/mAP50-95(B)"]].max().values, r[["metrics/mAP50(B)", "metrics/mAP50-95(B)"]].max().values)
