# Echtzeit-Benchmark: Detector + WiLoR (LoRA r16) auf Thor

Stand 2026-12-21. Skript: `benchmark.py`, Rohdaten: `results.json`, `tegrastats.log`.

## Setup
- Jetson AGX Thor, Power Mode MAXN, torch 2.14.1+cu130, ultralytics 8.4.191
- Pipeline wie in `training/evaluate.py`: YOLO-Handdetektor (conf 0.1) -> WiLoR mit `outputs/wilor_lora/lora_r16/best.pt`
- 135 Frames 1280x720 aus subjC gloved (open, operation, pinch; cam0-2), im RAM vorgeladen (kein Disk-I/O), 15 Frames Warmup
- Batch 1 = ein Frame, im Mittel 1.89 Hände pro Frame (beide Hände gehen als ein WiLoR-Batch)
- Zeiten mit `torch.cuda.synchronize()` pro Stage, Median (p95 in Klammern), in ms

## Ergebnis

| Stage | FP32 | WiLoR FP16 + YOLO FP16 | WiLoR BF16 + YOLO FP16 |
|---|---|---|---|
| Detector (YOLO) | 17.1 (18.0) | 9.6 (10.6) | 9.5 (10.6) |
| WiLoR Preprocessing (Crop, CPU) | 19.0 (60.8) | 9.6 (35.3) | 9.0 (35.0) |
| WiLoR Forward gesamt | 171.9 (174.4) | 42.4 (49.0) | 41.9 (49.3) |
| davon ViT-Backbone | 159.7 | 32.9 | 32.6 |
| Postprocessing | 0.8 | 0.5 | 0.5 |
| **Total pro Frame** | **209.7 (249.8)** | **69.5 (94.7)** | **68.5 (95.5)** |
| **FPS (Median)** | **4.8** | **14.4** | **14.6** |
| Peak CUDA-Speicher | 7.8 GB | 4.2 GB | 4.2 GB |
| 2D-Abweichung zu FP32 | - | 0.46 px | 2.76 px |

- WiLoR hat 645M Parameter, davon 635M im ViT-Backbone.
- GPU-Leistung (tegrastats VDD_GPU) Median 23 W, max 36 W. System-RAM blieb bei ca. 46 GB (davon der Großteil andere Prozesse).
- FP16 ist praktisch verlustfrei (0.46 px), BF16 weicht stärker ab (2.8 px). Für Inferenz also FP16.

## Bottleneck
Das ViT-Backbone von WiLoR: 33 ms von 70 ms (FP16). Danach Detector (10 ms), CPU-Preprocessing (10 ms, mit Ausreißern bis 35 ms) und der Rest von WiLoR (Refinement, ca. 9 ms).

## Ist 30 FPS erreichbar?
Mit dem aktuellen PyTorch-Code nicht (14 FPS). Mit den folgenden Schritten sieht 30 FPS (33 ms) auf Thor realistisch aus, aber knapp:

| Maßnahme | Erwartete Ersparnis (Schätzung) | Aufwand |
|---|---|---|
| ViT-Backbone mit TensorRT FP16 (oder FP8 auf Thor/Blackwell) | 33 -> ca. 12-18 ms | mittel |
| Crop/Preprocessing auf der GPU (grid_sample statt ViTDetDataset auf der CPU) | 10 -> ca. 1-2 ms, p95-Ausreißer weg | klein |
| YOLO als TensorRT-Engine, ggf. kleinere imgsz | 10 -> ca. 3-5 ms | klein (`model.export(format="engine")`) |
| Detector nur alle N Frames, sonst Box aus den Keypoints des letzten Frames | Detector im Mittel nahezu 0 | klein-mittel |
| Detector und WiLoR in zwei Threads/Streams pipelinen | Durchsatz statt Latenz, Total -> ca. max(Stage) | mittel |
| Restliches WiLoR (Refinement) mit TensorRT / torch.compile | 9 -> ca. 4 ms | mittel |

Grob: TensorRT-Backbone + GPU-Crop + Detector-Tracking ergibt ca. 15 + 2 + 2 + 5 = ca. 25 ms, also ca. 35-40 FPS Latenzbudget. Weitere Reserve nur über ein kleineres Backbone (z.B. ViT-B/Distillation), was aber Neutraining bedeutet.

Hinweis: Ein Frame mit nur einer Hand ist etwas schneller; die Zahlen gelten für den Normalfall mit zwei Händen.
