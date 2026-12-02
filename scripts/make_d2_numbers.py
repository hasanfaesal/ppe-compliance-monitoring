"""docs/d2/d2numbers.tex: macros for the final report and slides (D1 macros are re-used from docs/numbers_auto.tex)."""
import json
B = lambda k: json.load(open(f"results/bench/{k}.json"))
m8, m4, m2, o8 = B("box_openvino_640_t0"), B("box_openvino_640_t4"), B("box_openvino_640_t2"), B("box_ort_640_t0")
S = json.load(open("results/d2_speed.json")); R = json.load(open("results/d2_robustness.json")); C, F = R["conditions"], R["fixes"]
FA = json.load(open("results/d2_false_alarms_ViT-L-14_thr0.5.json")); FB = json.load(open("results/d2_false_alarms_ViT-L-14_thr0.141.json"))
Sc = json.load(open("results/d2_scaling.json")); mach = m8["machine"]
det = m8["ms_per_frame"]["detect"]; tot = sum(m8["ms_per_frame"].values())
M = {"fpsMain": f"{m8['fps_end_to_end']:.0f}", "fpsFour": f"{m4['fps_end_to_end']:.0f}", "fpsTwo": f"{m2['fps_end_to_end']:.0f}",
     "ortMain": f"{o8['fps_end_to_end']:.1f}", "rssMain": str(m8["peak_rss_mb"]), "detPct": f"{100*det/tot:.0f}",
     "remotePC": f"{mach['cpu']} (Intel Xeon, 4th/5th-gen Scalable class with AVX-512 and AMX), {mach['logical_cpus']} vCPUs (KVM virtual machine), {mach['ram_gb']}\\,GB RAM, no GPU, Debian GNU/Linux 13, Python {mach['python']}, OpenVINO {mach['openvino'].split('-')[0]}, ONNX Runtime {mach['onnxruntime']}",
     "remotePCshort": f"Xeon, {mach['logical_cpus']} vCPU, {mach['ram_gb']}\\,GB, no GPU",
     "msPT": f"{S['PyTorch FP32 @640']['ms_total']:.0f}", "msORT": f"{S['ONNX Runtime FP32 @640']['ms_total']:.0f}", "msOVf": f"{S['OpenVINO FP32 @640']['ms_total']:.0f}", "msOVi": f"{S['OpenVINO INT8 @640']['ms_total']:.0f}",
     "yoloCpu": f"{json.load(open('results/d2_rtdetr_vs_yolo_cpu.json'))['yolo11s_ms']:.0f}", "rtdetrCpu": f"{json.load(open('results/d2_rtdetr_vs_yolo_cpu.json'))['rtdetr_l_ms']:.0f}",
     "robCleanNH": f"{C['clean']['R_at_0.25']['no_helmet']:.2f}", "robNoiseNH": f"{C['noise']['R_at_0.25']['no_helmet']:.2f}",
     "robCleanP": f"{C['clean']['R_at_0.25']['person']:.2f}", "robNoiseP": f"{C['noise']['R_at_0.25']['person']:.2f}",
     "robNoiseMap": f"{C['noise']['mAP50']:.3f}", "robFixMap": f"{F['noise']['mAP50']:.3f}", "robFixP": f"{F['noise']['R_at_0.25']['person']:.2f}",
     "faMin": f"{FA['hours']*60:.0f}", "faHours": f"{FA['hours']:.2f}", "faTotal": str(FA["alerts_before"]), "faTrue": str(FA["true_before"]), "faFalseRaw": str(FA["false_before"]),
     "faRateRaw": f"{FA['fa_per_hour_before']:.1f}", "faKeptTrue": str(FA["true_kept"]), "faKeptFalse": str(FA["false_kept"]), "faRate": f"{FA['fa_per_hour_after']:.1f}",
     "faRateLoose": f"{FB['fa_per_hour_after']:.1f}", "faKeptTrueLoose": str(FB["true_kept"]), "faKeptFalseLoose": str(FB["false_kept"]),
     "scaleShort": f"1/2/4 streams: {Sc['1']['fps_min_stream']:.0f}/{Sc['2']['fps_min_stream']:.0f}/{Sc['4']['fps_min_stream']:.0f} fps each, {Sc['4']['peak_rss_total_mb']/1024:.1f}\\,GB for 4",
     "scaleText": (f"One stream runs at {Sc['1']['fps_min_stream']:.0f}\\,fps, two at {Sc['2']['fps_min_stream']:.0f}\\,fps each and four at {Sc['4']['fps_min_stream']:.0f}\\,fps each; "
                   f"total throughput saturates at about {max(Sc[k]['fps_total'] for k in Sc):.0f}\\,fps because the eight vCPUs are shared, and memory grows linearly "
                   f"($\\approx${Sc['1']['peak_rss_total_mb']}\\,MB per stream, {Sc['4']['peak_rss_total_mb']/1024:.1f}\\,GB for four). At the 10\\,fps target the remote PC can therefore serve "
                   f"about {int(max(Sc[k]['fps_total'] for k in Sc)//10)} cameras at 10\\,fps each (twice as many with \\texttt{{--stride 2}}); a 2-core laptop serves one.")}
open("docs/d2/d2numbers.tex", "w").write("\\input{../numbers_auto}\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
print(json.dumps(M, indent=0)[:1500])
