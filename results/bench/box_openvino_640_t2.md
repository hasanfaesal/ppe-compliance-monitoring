# PPE pipeline benchmark - Intel(R) Xeon(R) Processor

| item | value |
|---|---|
| model | weights/export/yolo11s_ppe_640_int8_openvino_model |
| backend | OpenVINO |
| precision | INT8 |
| device | intel:cpu |
| imgsz | 640 |
| video | 1920x1080 @ 29.97 fps |
| frames | 600 |
| fps_end_to_end | 23.55 |
| latency_p50_ms | 40.3 |
| latency_p95_ms | 54.1 |
| peak_rss_mb | 647 |
| cpu_percent_mean | 189.7 |
| cpu_percent_of_machine | 23.7 |
| target_10fps_cpu_met | True |
| ms decode | 2.03 |
| ms detect | 39.12 |
| ms track | 0.94 |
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
