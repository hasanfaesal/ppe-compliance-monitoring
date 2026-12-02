# PPE pipeline benchmark - Intel(R) Xeon(R) Processor

| item | value |
|---|---|
| model | weights/export/yolo11s_ppe_960_int8_openvino_model |
| backend | OpenVINO |
| precision | INT8 |
| device | intel:cpu |
| imgsz | 960 |
| video | 1920x1080 @ 29.97 fps |
| frames | 600 |
| fps_end_to_end | 20.39 |
| latency_p50_ms | 47.5 |
| latency_p95_ms | 62.1 |
| peak_rss_mb | 714 |
| cpu_percent_mean | 345.9 |
| cpu_percent_of_machine | 43.2 |
| target_10fps_cpu_met | True |
| ms decode | 1.78 |
| ms detect | 45.93 |
| ms track | 0.96 |
| ms logic | 0.36 |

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
