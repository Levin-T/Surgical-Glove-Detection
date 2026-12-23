# TensorRT FP16 für WiLoR (LoRA r16) + YOLO auf Thor

Stand 2026-12-21. Gleiches Setup wie `../report.md`: Jetson AGX Thor MAXN, 135 Frames 1280x720 subjC gloved, 15 Frames Warmup, Batch = ein Frame (im Mittel 1.89 Hände), Zeiten mit `cuda.synchronize` pro Stage, Median (p95) in ms. Jede Variante lief in einem eigenen Prozess.

Dateien: `export.py` (LoRA-Merge, ONNX, trtexec, YOLO), `bench_trt.py` (Messung), `compare.py` (Genauigkeit), `run_bench.sh`, Rohdaten in `results/` (JSON, Logs, tegrastats je Variante), trtexec-Logs in `engines/*.log`. Die Engines selbst (je ca. 1.3 GB) liegen nur auf Thor unter `outputs/realtime_benchmark/tensorrt/engines/`.

## Was gebaut wurde
- LoRA (r16, qkv + proj, 64 Layer) in die Basisgewichte gemergt: W' = W + alpha/r * B A. Maximale Änderung des 3D-Outputs durch den Merge < 0.001 mm.
- ONNX (opset 17, Legacy-Exporter, FP32-Gewichte) mit dynamischem Batch 1..4 Hände:
  - `backbone_fp16.engine`: nur der ViT (635M)
  - `full_fp16.engine`: ganzes WiLoR (ViT + RefineNet + MANO), Ausgabe pred_cam + 21 3D-Keypoints
- `detector.engine`: YOLOv8m-pose FP16, feste Eingabe 288x512 (so letterboxt PyTorch 1280x720 bei imgsz 512).
- trtexec `--fp16`, TensorRT 10.13.3 (System-Installation). Build: Backbone 56 s, ganzes WiLoR 103 s, YOLO 524 s.

Stolpersteine beim Export:
- `torch.cross` ohne `dim` in WiLoRs `rot6d_to_rotmat` bricht den ONNX-Export ab (`roll` mit dim=None). Gelöst durch eine explizite Kreuzprodukt-Formel nur während des Exports.
- YOLO: der Detector wurde mit imgsz 512 trainiert. Ein erster Engine-Build mit 384x640 lieferte systematisch kleinere Boxen (Keypoint-Abweichung p95 235 px). Mit 288x512 stimmt es.
- Ultralytics' `format="engine"` will `tensorrt-cu13>=10.15` per pip ins venv installieren. Abgebrochen, Engine stattdessen mit trtexec gebaut und Ultralytics' Metadaten-Header davorgesetzt.

## Latenz

| Stage | PyTorch FP32 | PyTorch FP16 (vorher) | TRT Backbone | TRT WiLoR komplett | TRT WiLoR + TRT YOLO |
|---|---|---|---|---|---|
| Detector (YOLO) | 17.6 (18.6) | 11.6 (13.4) | 9.5 (10.8) | 10.2 (12.8) | **5.2 (6.8)** |
| Preprocessing (Crop, CPU) | 19.5 (61.9) | 12.6 (41.2) | 9.6 (34.7) | 12.5 (42.1) | 17.9 (49.6) |
| WiLoR Forward gesamt | 164.5 | 45.2 (48.1) | 20.8 (23.2) | **12.2 (14.6)** | 12.7 (16.4) |
| davon ViT-Backbone | 151.1 | 34.3 | **11.6** | (in Engine) | (in Engine) |
| Postprocessing | 0.9 | 0.6 | 0.5 | 0.7 | 0.8 |
| **Total** | 203.4 (247.5) | 74.1 (102.2) | 43.3 (67.6) | 38.4 (69.4) | **37.5 (70.6)** |
| **FPS Median / Mittel** | 4.9 / 4.8 | 13.5 / 12.4 | 23.1 / 19.5 | 26.1 / 21.6 | **26.7 / 22.4** |

(Letzte Spalte = `trt_lean`, reine TensorRT-Variante; `trt_full_yolo` misst dasselbe mit 37.8 ms / 26.4 FPS.)

- Backbone 34 -> 11.6 ms (3x), ganzes WiLoR 45 -> 12.2 ms (3.7x), YOLO 11.6 -> 5.2 ms (2.2x).
- Der GPU-Teil pro Frame ist jetzt ca. 18 ms. Der größte Block ist jetzt das CPU-Cropping (`ViTDetDataset`): 12-18 ms Median, p95 35-50 ms. Deshalb liegt FPS im Mittel (22) deutlich unter dem Median (26).
- Auffällig: mit TRT-YOLO wird das CPU-Cropping langsamer (12.5 -> 17.9 ms), obwohl am Crop-Code nichts geändert ist. Vermutlich CPU-/Python-Konkurrenz (Ultralytics' Engine-Backend), nicht weiter untersucht. Thor ist zudem mit anderen Prozessen geteilt (ca. 44 GB RAM belegt durch andere Nutzer).

## Speicher (VRAM = Unified Memory)

| Variante | PyTorch-Allocator Peak | System-weit Steady (Δ ggü. Prozessstart) | System-weit Peak |
|---|---|---|---|
| PyTorch FP32 | 2.9 GB | 4.4 GB | 4.8 GB |
| PyTorch FP16 (autocast) | 4.1 GB | 6.6 GB | 6.7 GB |
| TRT Backbone (WiLoR-Rest in PyTorch) | 0.27 GB | 4.9 GB* | 5.1 GB* |
| TRT WiLoR komplett | 0.18 GB | 5.0 GB* | 5.2 GB* |
| **Rein TensorRT (WiLoR + YOLO, PyTorch-WiLoR nie geladen)** | 0.01 GB | **1.4 GB** | **1.5 GB** |

- System-weit = `/proc/meminfo` MemTotal - MemAvailable, alle 20 ms gesampelt, minus Wert vor CUDA-Init; das deckt sich mit `cudaMemGetInfo` (auf Thor ebenfalls system-weit). Enthält CUDA-Kontext und Bibliotheken (ca. 0.7 GB).
- Engine-Größe: WiLoR komplett 1.29 GB Gewichte (FP16) + 47 MB Aktivierungsspeicher bei bis zu 4 Händen. YOLO-Engine 56 MB.
- *In den Mischvarianten wird erst das PyTorch-WiLoR (FP32, 2.6 GB) geladen und danach freigegeben. Der Speicher geht nicht ganz ans System zurück, daher sind diese Zeilen zu hoch. Der saubere Wert ist die Zeile "Rein TensorRT": ca. 1.4 GB statt 6.6 GB mit PyTorch FP16, also etwa 4.7x weniger.
- PyTorch FP16 braucht mehr als FP32, weil autocast die FP32-Gewichte behält und zusätzlich FP16-Kopien cached.

## Genauigkeit (2D-Keypoints, px, Mittel über 21 Gelenke pro Hand, 255 Hände)

| Variante | vs. PyTorch FP16: Mittel / p95 / max | vs. PyTorch FP32: Mittel |
|---|---|---|
| PyTorch FP16 | - | 0.45 |
| TRT Backbone | 0.20 / 0.52 / 1.2 | 0.46 |
| TRT WiLoR komplett | 0.24 / 0.58 / 0.9 | 0.46 |
| TRT WiLoR + TRT YOLO | 0.34 / 0.76 / 2.1 | 0.45 |

Alle Frames hatten in allen Varianten dieselbe Anzahl Hände. Die TRT-FP16-Engines sind genauso nah an FP32 wie PyTorch FP16 (ca. 0.45 px), also praktisch verlustfrei. Zum Vergleich: der Testfehler des Modells liegt bei 6.5 px.

## Nächste Schritte
1. Crop auf die GPU (affine `grid_sample` statt `ViTDetDataset` auf der CPU): spart ca. 12-18 ms und die p95-Ausreißer. Danach Total ca. 20 ms, also ca. 45-50 FPS.
2. Detector nur alle N Frames, sonst Box aus den Keypoints des letzten Frames (Tracking).
3. Detector und WiLoR in zwei CUDA-Streams/Threads pipelinen (Durchsatz statt Latenz).
4. Optional FP8/INT8 für den ViT (Thor/Blackwell), braucht Kalibrierung und Genauigkeitscheck.
5. Für den Einsatz: einen schlanken Inferenzpfad bauen, der nur die Engines lädt (wie `trt_lean`), ohne PyTorch-WiLoR.

---

# Teil 2: Maximale FPS (Stand 2026-12-22)

Skript: `fast_pipeline.py` (Varianten unten), `quantize.py` (FP8/NVFP4), `run_final.sh`; Rohdaten `results/fast_pipeline_full_*.json`.

**Setup:** jetzt 450 *aufeinanderfolgende* Frames (subjC gloved open/operation/pinch × cam0-2 × Frames 100-149; Tracking braucht Folgeframes). Genauigkeit gegen die Hand-Labels (2D, 629 gelabelte Hände). Throughput = Frames / Wandzeit, Latenz = pro Frame (Median/p95). Nur TensorRT, kein PyTorch-WiLoR.

## Ergebnis (Throughput in FPS, Genauigkeit vs. Labels: Mittel / p95 in px, gefundene Hände)

| Variante | WiLoR FP16 | WiLoR FP8 | Fehler vs. Labels (FP8) |
|---|---|---|---|
| Ausgangspunkt (CPU-Crop, Ultralytics-YOLO) | 21.7 | 25.2 | 7.62 / 10.1, 617/629 |
| Crop auf der GPU (`grid_sample`) | 58.2 | 60.5 | 7.63 / 10.0, 617/629 |
| + Detector parallel im 2. Thread | 65.1 | 74.8 | 7.63 / 10.0, 617/629 |
| **Ganzer Frame als ein CUDA-Graph, ohne Anti-Alias-Blur** | 88.9 | **105.8** (9.2 ms, p95 10.9) | **7.60 / 9.9, 618/629** |
| Ganzer Frame als CUDA-Graph, mit Blur | 73.1 | 84.0 | 7.60 / 9.9, 618/629 |
| Tracking: Detector nur jeden 3./5. Frame | 71.0 / 75.0 | 77.1 / 85.2 | 9.67 / 13.2 bzw. 9.53 / 13.7 |

Bestes Ergebnis ohne Genauigkeitsverlust: **~106 FPS, 9.2 ms pro Frame** (vorher 26.7 FPS / 37.5 ms, ursprünglich 13.5 FPS mit PyTorch FP16). Speicher systemweit ca. 1.2 GB für die Pipeline (gemessen 2.4 GB inkl. 1.24 GB vorgeladener Testframes).

## Was die Schritte bringen
1. **Crop auf der GPU:** `ViTDetDataset` (CPU) durch dieselbe Affin-Abbildung mit `F.grid_sample` ersetzt (inkl. Spiegelung linker Hände). Abweichung 0.2 px, 12-18 ms + p95-Ausreißer weg. Größter Einzelgewinn.
2. **FP8 für den ViT** (NVIDIA ModelOpt, PTQ, nur die Linear-Layer der 32 Blöcke, kalibriert auf 248 Crops aus subjA/subjB, nie subjC): Engine 9.5 -> 7.0 ms (Batch 2), Engine-Datei 1.29 -> 0.66 GB, Genauigkeit +0.05 px.
3. **Ein CUDA-Graph pro Frame:** Letterbox auf der GPU -> YOLO-Engine -> beste Box pro Klasse (links/rechts) -> beide Crops -> WiLoR-Engine (immer Batch 2) -> Pixel. Pro Frame nur eine Kopie hin, eine zurück, ein Sync. Die beste Box pro Klasse ist genau das, was NMS + "sicherste Box pro Seite" behält, daher kein NMS nötig. Ersetzt den Ultralytics-Overhead (5 ms -> YOLO-Engine 1.4 ms).
4. **Anti-Alias-Blur weglassen:** WiLoR blurt das ganze Bild vor dem Crop, wenn die Box > 560 px ist (hier 37 % der Frames), mit sigma nur 0.05-0.4 px. Auf der GPU kostet das 2.5 ms (gruppierte Convs auf 1280x720 sind auf Thor langsam), bringt aber messbar nichts (7.60 px mit und ohne). Steuerbar mit `WILOR_BLUR=0/1`.

## Was nicht geholfen hat
- **Tracking** (Box aus den Keypoints des letzten Frames, Detector nur jeden N-ten Frame): Median-Fehler gleich, aber Ausreißer bis 300 px (Box driftet, Seiten vertauscht), Mittel 7.6 -> 9.5 px. Mit dem Frame-Graph ist der Detector ohnehin nur noch 1.4 ms, daher lohnt es sich nicht.
- **NVFP4** (4 Bit): volles NVFP4 scheitert am ONNX-Export (Legacy-Exporter erzeugt statische FP4-Aktivierungs-Q/DQ, die ModelOpts Konverter nicht verarbeitet). Nur 4-Bit-Gewichte (W4A16) baut, ist aber langsamer: 15.5 ms statt 7.0 (Dequantisierung, keine FP4-GEMMs).
- **Eigener CUDA-Stream** statt Default-Stream: kein messbarer Unterschied.

## Wo die Zeit jetzt hingeht (FP8, Frame-Graph, ~9.2 ms)
WiLoR-Engine ca. 7-8 ms (ViT, Batch 2), YOLO-Engine 1.4 ms, Rest < 0.5 ms. Mehr geht nur noch am ViT selbst: echtes FP8 inkl. Attention (dynamo-Export), Distillation auf ViT-B/L, oder bei nur einer Hand Batch 1.

## Hinweise
- Engines liegen nur auf Thor (`engines/`, 11 GB inkl. ONNX-Zwischendateien); Thor hat noch 15 GB frei. Die ONNX-Dateien (`engines/full*/`) können gelöscht werden, sie lassen sich mit `export.py`/`quantize.py` neu erzeugen.
- `nvidia-modelopt` 0.49 ist jetzt im venv installiert. Es hatte `onnxruntime` und `onnx` herabgestuft; beide sind wieder auf den vorherigen Versionen (1.31.1 / 1.24.0, `labeling/keypoints.py` nutzt onnxruntime).
- Die Detector-Auswahl im Frame-Graph nimmt immer die beste Box je Seite; ein Frame mit Box > 1400 px (Blur-Kernel zu breit) fällt automatisch auf den normalen Pfad zurück.
