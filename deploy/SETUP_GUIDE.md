# Setup guide for a site technician

This guide installs the PPE compliance monitor on one site PC or laptop. Nothing is sent over the internet, and no video is stored.

## 1. Hardware
- A PC or laptop with **4 or more CPU threads** and **4 GB of free RAM**. Allow 8 GB if the alert-time head check (`--verify`) is on.
- No GPU is needed. An Intel integrated GPU is used automatically if OpenVINO detects it.
- Windows 10/11 or Linux.
- A wired network connection to the camera's RTSP stream (1080p, 25-30 fps).

## 2. Install and benchmark (one command)
1. Install Python 3.11-3.13 from python.org and tick "Add to PATH".
2. Unzip the repository, then unzip `weights_export_openvino_onnx.zip` into `weights/` so that `weights/export/` exists.
3. Double-click `deploy\laptop_benchmark.bat`. On Linux, run `bash deploy/laptop_benchmark.sh`.
   - The first run creates `.venv-deploy`, installs the pinned CPU packages (about 1 GB of download) and downloads a 1080p test clip.
   - It then measures OpenVINO INT8/FP16 on the CPU, OpenVINO FP16 on the Intel iGPU (if present), the ONNX Runtime fallback and INT8 at 960 px.
4. Open `results/laptop/<computer>_summary.md`.
   - Continue only if one configuration shows **>= 10 fps**.
   - If none does, use `--stride 2` (process every second frame).

## 3. Mark the danger zone
1. Take one frame from the camera, for example with VLC: Video -> Take snapshot.
2. Write the polygon corners as fractions of the image width and height to `configs/<camera>.json`. Copy `configs/zone_full.json` as a template.
3. A worker counts as inside the zone when the bottom-centre of their box (their feet) is inside the polygon.

## 4. Run
    .venv-deploy\Scripts\python deploy\run_site.py --video rtsp://user:pass@CAMERA_IP/stream1 --zone configs\gate1.json --camera gate1 --verify 0.5 --retention_days 30

- `--verify 0.5` turns on the CLIP head check before every no_helmet alert, which cuts false alarms from dark hard hats. It downloads the model once (about 1.7 GB).
- Run one process per camera. On weaker machines add `--stride 2`.

## 5. Dashboard and records
- Open `site_store/index.html` in a browser on the safety officer's PC.
- Every snapshot has all heads pixelated. `alerts.jsonl` holds time, camera, zone, track ID, violation and duration.
- Records older than `--retention_days` are deleted automatically. Only the safety officer and the site manager should have access to the `site_store` folder (set the folder permissions).

## 6. Start automatically
- **Windows:** in Task Scheduler, create a task that runs "at log on", with the command line from step 4 and "Start in" set to the repository folder.
- **Linux:** use a systemd service with `Restart=always`.

## 7. Acceptance check after installation
1. Walk into the zone without a helmet and stay for 5 s. Exactly **one** alert must appear, with your head pixelated.
2. Walk in with a helmet. No alert should appear.
3. Review the alert list every week and report false alarms to the project team.
