# Manual review of model-assisted tracking GT (bf21, 300-315 s, every 5th frame = 90 frames)
Auto GT: COCO YOLO11x (imgsz 1920, conf 0.3) + BoT-SORT. Reviewed with per-ID crop sheets (first/mid/last frame).
Corrections:
- merged ID fragments of the same worker: 50->1 (bent worker, yellow vest), 21->3 (dark sleeves, yellow vest),
  16->17 (grey T-shirt, top right), 40->49 (white helmet, top right, occluded ~2 s), 4->9 (orange worker entering at left edge)
- deleted 41 (duplicate box on worker 40/49 at frame 201) and 34 (one box spanning two overlapping orange workers)
- kept 14 (separate worker visible in one frame next to ID 3)
Limitations: missed persons were not re-drawn, so GT recall is bounded by YOLO11x at full resolution.
