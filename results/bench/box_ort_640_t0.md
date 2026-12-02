# PPE pipeline benchmark - Intel(R) Xeon(R) Processor

| item | value |
|---|---|
| model | weights/export/yolo11s_ppe_640_fp32.onnx |
| backend | ONNX Runtime |
| precision | FP32.ONNX |
| device | cpu |
| imgsz | 640 |
| video | 1920x1080 @ 29.97 fps |
| frames | 600 |
| fps_end_to_end | 7.26 |
| latency_p50_ms | 128.6 |
| latency_p95_ms | 235.1 |
| peak_rss_mb | 755 |
| cpu_percent_mean | 675.4 |
| cpu_percent_of_machine | 84.4 |
| target_10fps_cpu_met | False |
| ms decode | 4.74 |
| ms detect | 131.33 |
| ms track | 1.14 |
| ms logic | 0.43 |

```
{
 "host": "grok-bot-vm-375219819",
 "os": "Linux-6.12.113+-x86_64-with-glibc2.41",
 "python": "3.13.5",
 "cpu": "Intel(R) Xeon(R) Processor",
 "logical_cpus": 8,
 "physical_cpus": 8,
 "ram_gb": 15.6,
 "openvino": "2026.5.0-23836-f36b4c17f38-releases/2026/5",
 "ov_devices": {
  "CPU": "Intel(R) Xeon(R) Processor"
 },
 "onnxruntime": "1.32.0"
}
```
