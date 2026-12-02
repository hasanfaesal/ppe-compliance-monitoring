# PPE Compliance Monitoring — AIC-304 Computer Vision CCP (Deliverables 1 and 2)

Real-time helmet / hi-vis vest compliance on construction-site CCTV:
**detector (YOLO11s or RT-DETR-L) → ByteTrack (persons) → box-overlap PPE-to-person association → EMA smoothing + polygon danger zone + 3 s rule → one alert per worker per event.**

Team: **Hasan Faisal (01-136232-017)**, **Ammar Ali (01-136232-033)** — BS(AI)-7A, Bahria University Islamabad, Fall 2026.


Repository: https://github.com/hasanfaesal/ppe-compliance-monitoring. Weights, ONNX/OpenVINO exports, the labelled site frames and the demo video are attached to the [Releases page](https://github.com/hasanfaesal/ppe-compliance-monitoring/releases) (not in git).

## Results (held-out test sets, NVIDIA L4, imgsz 640, seed 0)
| Model | Test set | mAP@0.5 | mAP@0.5:0.95 | R person | R helmet | R no_helmet | R vest | R no_vest | fps L4 (FP16) | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11s (public data only) | combined | 0.861 | 0.503 | 0.845 | 0.835 | 0.823 | 0.812 | 0.826 | 83 (89) | 9.41M |
|  | public | 0.892 | 0.530 | 0.946 | 0.906 | 0.823 | 0.918 | 0.821 |  |  |
|  | local | 0.804 | 0.510 | 0.646 | 0.736 | – | 0.709 | – |  |  |
| **YOLO11s** (chosen) | combined | 0.866 | 0.530 | 0.851 | 0.853 | 0.823 | 0.792 | 0.799 | 85 (85) | 9.41M |
|  | public | 0.896 | 0.546 | 0.946 | 0.906 | 0.823 | 0.886 | 0.799 |  |  |
|  | local | 0.786 | 0.533 | 0.656 | 0.682 | – | 0.680 | – |  |  |
| RT-DETR-L (25 ep) | combined | 0.871 | 0.570 | 0.887 | 0.899 | 0.887 | 0.789 | 0.899 | 40 (40) | 31.99M |
|  | public | 0.910 | 0.596 | 0.977 | 0.937 | 0.887 | 0.888 | 0.906 |  |  |
|  | local | 0.786 | 0.549 | 0.682 | 0.777 | – | 0.657 | – |  |  |

Recall at max-F1 confidence; combined = 191 public + 42 site test images (never used for training or model selection).

**Acceptance targets** (person recall ≥ 0.90, no_helmet recall ≥ 0.85) at the deployment threshold conf = 0.25 (CPU evaluation, `results/operating_points.json`):

| Model | Test set | R person @0.25 | R no_helmet @0.25 | R person @0.05 | R no_helmet @0.05 |
|---|---|---|---|---|---|
| YOLO11s | combined | 0.872 | 0.823 | 0.895 | 0.887 |
| YOLO11s | local | 0.669 | – | 0.703 | – |
| RT-DETR-L | combined | 0.906 | 0.903 | 0.926 | 0.919 |
| RT-DETR-L | local | 0.724 | – | 0.771 | – |

RT-DETR-L meets both targets on the combined held-out set; YOLO11s misses by ≈0.03 at conf 0.25 (0.895 / 0.887 at conf 0.05). On the site-only frames person recall is 0.67–0.72 (occluded, crouching, overlapping workers) – see the tech note.

**Tracking** (ByteTrack, labelled 15 s clip, 90 GT frames, 352 boxes, 10 IDs):

| Detector | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|
| YOLO11s | 0.736 | 0.544 | 14 | 35 | 44 |
| RT-DETR-L | 0.653 | 0.580 | 11 | 38 | 73 |

Pipeline on 1080p with YOLO11s @960 px on the L4: decode 1.81 ms, detect 16.75 ms, track 1.42 ms, logic 0.65 ms per frame.

Training budget: 25 epochs each. YOLO11s: 25 epochs on the L4 (batch 16). RT-DETR-L: epoch 1 on the L4 (batch 16), then 24 epochs on a Colab A100 (batch 32) from that checkpoint. RT-DETR is ~3.5× slower per epoch, so it got more GPU time. The earlier 12-epoch RT-DETR-L (combined mAP50 0.847 / mAP50-95 0.514, recall at conf 0.25: person 0.908, no_helmet 0.912) is kept in `results/rtdetr_12ep/`.

Acceptance targets (brief): person recall ≥ 0.90 and no_helmet recall ≥ 0.85 on the held-out test set — see the tech note
(`docs/technote.pdf`) for the full discussion.

## Repository layout
```
ppe/                 pipeline package
  association.py     box-overlap PPE->person assignment (containment x body band x axis, Hungarian)
  violation.py       EMA smoothing, hysteresis, zone test, 3 s timer, one alert per event
  pipeline.py        video -> detections -> ByteTrack -> association -> alerts, renders annotated mp4
configs/             danger-zone polygons (normalised x,y)
scripts/
  prepare_public.py  download + merge the two public datasets into 5 classes
  extract_local_frames.py  re-create the 113 full-res site frames from the Commons videos
  stage1_prelabel.py / prelabel_v2.py   model-assisted pre-labelling of site frames
  prepare_local.py   split local frames + 2x2 tiles (small-object fix)
  build_trainset.py  repeat-factor sampling (class-imbalance fix)
  stage2_train.sh    trains YOLO11s and RT-DETR-L (resumable)
  evaluate.py        mAP / per-class P,R / fps;  final_eval.sh runs everything
  mot_gt.py, mot_run.py, mot_eval.py   tracking GT, tracker run, MOTA/IDF1/IDsw
  failure_cases.py   error mining for the error analysis
  make_tables.py     LaTeX tables + trade-off chart from results/*.json
data/local_site_subset/  113 labelled site frames (YOLO txt; images at 1280x720, labels are normalised so they also
                         fit the 1920x1080 originals from extract_local_frames.py) + review_log.txt
data/mot_clip/       tracking ground truth (MOT format) + review log
results/             all metric JSON/CSV files, alert logs of the demo
docs/                tech note (LaTeX + PDF) and figures
```

## Classes
`0 person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest` (any hi-vis garment with reflective tape, incl. orange coveralls, counts as `vest`).

## Data sources and licences
| Data | Source | Licence |
|---|---|---|
| Roboflow-100 construction-safety-gsnvb | https://universe.roboflow.com/object-detection/construction-safety-gsnvb (HF mirror `Francesco/construction-safety-gsnvb`) | CC BY 4.0 |
| ppe-detection-1 v2 (vincentspace) | https://universe.roboflow.com/vincentspace/ppe-detection-1-cniwr (HF mirror `VincentGOURBIN/ppe-detection`) | CC BY 4.0 |
| Site video bf21 | https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_21.webm (Acabashi) | CC BY-SA 4.0 |
| Site video bf13 | https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_13.webm (Acabashi) | CC BY-SA 4.0 |

**Local footage note.** The brief asks for ≥100 frames from the team's own site/campus footage. We had none, so the two
Commons videos (real site, fixed elevated camera, 1080p) **stand in for the self-recorded local footage**. 113 frames were
labelled (71 train/val from bf21 0–236 s and bf13; 42 test from bf21 240–332 s, a disjoint later window) with
model-assisted pre-labels that were checked and corrected by hand (see `data/local_site_subset/review_log.txt`).
The labelled subset and the demo video are derivatives of CC BY-SA 4.0 footage and are shared under the same licence.

## Setup
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # pinned versions used for all runs
```

## Reproduce
```bash
python scripts/prepare_public.py --out datasets/public
python scripts/extract_local_frames.py   # full-res local frames
# (labels in data/local_site_subset/labels)
bash scripts/stage2_train.sh             # on a GPU (Colab L4: ~65 min YOLO11s (25 ep), RT-DETR-L epoch 1 on the L4, then scripts/rtdetr_a100_24ep.sh on an A100: ~50 min for 24 ep)
bash scripts/final_eval.sh               # metrics, MOT, writes results/
```
Paths in the shell scripts assume Colab (`/content`); edit the top of each script for another machine.

## Run the pipeline on a video
```bash
python -m ppe.pipeline --weights weights/yolo11s_ppe.pt --video site.mp4 \
    --zone configs/zone_bf21_slab.json --out annotated.mp4 --log alerts.json --imgsz 960
```
Overlay: green = compliant, amber = violating but not yet alerted (timer shown), red = alerted; `H+/H-/H?`,
`V+/V-/V?` = helmet/vest worn / missing / not visible; `Z` = inside zone. `alerts.json` holds the alerts and a
per-worker compliance record (frames seen, fraction of time helmet/vest worn, alerts).

## Deliverable 2: local deployment (CPU, OpenVINO / ONNX Runtime)
Report: `docs/d2/report.pdf` (IEEEtran, 8 pages). Slides: `docs/d2/slides.pdf`. Speaker notes: `docs/d2/speaker_notes.pdf`.
Impact note: `docs/d2/impact_note.pdf`. Technician guide: [`deploy/SETUP_GUIDE.md`](deploy/SETUP_GUIDE.md).

Unzip `weights_export_openvino_onnx.zip` (Releases page) into `weights/`, so that `weights/export/yolo11s_ppe_640_int8_openvino_model/` exists.

| Result (remote PC: Intel Xeon, 8 vCPU, 15.6 GB, no GPU) | Value | Target |
|---|---|---|
| End-to-end 1080p, OpenVINO INT8 640 px, 8 / 4 / 2 vCPU | 44 / 34 / 24 fps | ≥ 10 fps |
| ONNX Runtime FP32 fallback, 4 threads | 17.5 fps | – |
| no_helmet recall drop after INT8 quantisation | −1.7 points | ≤ 5 points |
| Peak memory, detector + tracker + dashboard | 702 MB (3.7 GB with ViT-L head check) | ≤ 4 GB |
| False alarms on 78 min of unseen site video | 10.7/h without, **1.5/h** with head check (11/15 real alerts kept) | < 2/h |
| Robustness (low light, blur, noise) | noise weakest; denoise pre-filter mAP 0.666 → 0.838 | – |
| Scaling, 1 / 2 / 4 streams | 53 / 30 / 13 fps per stream | bonus |

```bash
# one-command laptop benchmark (creates .venv-deploy, installs, downloads a 1080p clip, writes results/laptop/<host>_summary.md)
deploy\laptop_benchmark.bat            # Windows
bash deploy/laptop_benchmark.sh        # Linux
# site run: alerts + pixelated snapshots + static dashboard in site_store/
python deploy/run_site.py --video rtsp://CAMERA/stream --zone configs/zone_full.json --camera gate1 --verify 0.5 --retention_days 30
# reproduce (datasets unpacked under ../d2/datasets/{public,local}/{val,test}; see scripts/d2_*.sh for the exact runs)
python deploy/export_models.py
python deploy/eval_variants.py --data configs/d2_test_combined.yaml configs/d2_test_local.yaml
python deploy/bench_device.py --video site_1080p.mp4          # one pipeline configuration; scripts/d2_run_bench.sh runs all
python deploy/robustness.py --model weights/export/yolo11s_ppe_640_int8_openvino_model
python deploy/scaling.py --video site_1080p.mp4
python scripts/make_d2_assets.py && python scripts/make_d2_numbers.py
```
`deploy/calib.yaml` points at the INT8 calibration images (public + local VAL splits); edit its `path` before exporting.

## Weights
`weights/yolo11s_ppe.pt` (chosen model, 19 MB), `weights/rtdetr_l_ppe.pt` (comparison model),
`weights/yolo11s_stage1_public.pt` (public-only ablation / pre-labeller). Weights are not committed to git; they are
shipped alongside the submission (see the tech note for links).

## Hardware / seeds
All training and evaluation: Google Colab, NVIDIA L4 24 GB, Python 3.13.16, torch 2.14.1+cu130, ultralytics 8.3.253,
`seed=0`.
