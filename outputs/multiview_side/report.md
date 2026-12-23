# Left/right and background hands from three cameras (2026-12-23)

Problem (outputs/detector_outlier_analysis/report.md): after the LoRA finetune, 60 gloved hands of the test subject
subjC still had > 100 px mean 2D error. All were wrong detector boxes: 49 left/right swaps in the side view
(camera 2), 10 hands of people in the background (camera 1), 1 face. The pipeline took the most confident box per
detector class in each image on its own.

New: `inference/multiview.py` (`HandSelector`) chooses the boxes of all three cameras together, online (only
current and past frames):

1. Per camera, overlapping left and right boxes become one candidate with both scores (threshold 0.1 as before).
2. Candidates of different cameras whose viewing rays meet within 6 cm are one 3D hand (triangulated box centers,
   lens distortion removed). Groups with the lowest ray distance first; a third camera counts as 2 cm less.
3. A box may not be more than 2x too small for the depth of its hand (a hand further back on the same ray, e.g. a
   person behind the subject). A box seen by one camera only gets its depth from its size (typical box 0.16 m).
4. Hands outside the work volume are dropped (box spanned by all labeled hand centers of subjA/subjB + 10 cm).
5. Each 3D hand continues the nearest hand of the last frames (within 15 cm). Its side is the sum of the class
   votes of all its cameras plus half of its track's vote from the frame before; two hands cannot share a side.

All parameters were chosen on subjA/subjB (sweeps of ray distance, size ratio, camera bonus, track memory, work
volume); subjC was only evaluated. One caveat: the size check and the camera bonus were added after looking at
the first subjC run (a background box and a box of the other hand joined to a 3-camera group in "operation");
their values were then picked on subjA/subjB, where they make no measurable difference.

Scripts: `dump_detections.py` (detector once on every frame of every camera, Thor GPU), `evaluate_boxes.py`
(box-level check against the labels, `fit` for work volume and box size), `evaluate_wilor.py` (WiLoR lora_r16
on the chosen boxes, same frames and metrics as training/evaluate.py), `fit.json`, `wilor_report.txt`,
`boxes_subjC.txt`. Raw detections and chosen boxes (`detections.npz`, `choices_*.pkl`) stay on the Thor.

## Result on subjC (test subject), WiLoR lora_r16, every 3rd frame

| | found | 2D mean | 2D median | > 100 px | MPJPE |
|---|---|---|---|---|---|
| gloved, one camera at a time | 98.6 % | 7.58 px | 4.80 px | 60 | 11.4 mm |
| gloved, three cameras together | **98.9 %** | **5.11 px** | 4.74 px | **3** | **10.6 mm** |
| gloved open, one camera | 97.7 % | 13.60 px | 5.23 px | 45 (6.1 %) | 14.7 mm |
| gloved open, three cameras | 99.6 % | 5.68 px | 4.96 px | 2 (0.3 %) | 12.2 mm |
| gloved operation, one camera | 97.8 % | 9.64 px | 5.27 px | 11 | 13.3 mm |
| gloved operation, three cameras | 97.0 % | 5.78 px | 5.24 px | 1 | 12.3 mm |
| bare, one camera | 99.9 % | 4.78 px | 4.57 px | 0 | 9.3 mm |
| bare, three cameras | 100.0 % | 4.78 px | 4.57 px | 0 | 9.3 mm |

By cause (gloved, 4483 labeled hands):

| before | after | hands |
|---|---|---|
| > 100 px, left/right swap | fine (every one better by > 5 px, on average by 132 px) | 30 |
| > 100 px, box on another hand or person (incl. swaps onto an unlabeled hand, background people, face) | fine | 27 |
| > 100 px | still > 100 px | 1 |
| > 100 px | no box any more | 2 |
| missing | found and fine | 30 |
| fine | still fine (1 of them > 5 px worse) | 4340 |
| fine | now > 100 px | 2 |
| fine | no box any more | 12 |

So: the outliers are almost gone (60 -> 3), more hands are found (+30, -14), and correct hands are not made worse
(4340 unchanged, mean change +0.01 px). The cost is 14 hands lost; found drops only in "operation" (97.8 -> 97.0 %), where both hands are close
together and only some cameras see each hand. Box-level, swaps went from 35 to 2 and boxes elsewhere from 31 to 4.

On subjA/subjB (tuning data, box level): gloved boxes elsewhere 253 -> 2, correct 7265 -> 7495, found
98.8 % -> 98.5 %; bare correct 7448 -> 7442 (swaps 2 -> 4).

## Speed with three cameras (Jetson AGX Thor, FP8 WiLoR, TensorRT, CUDA graphs)

`outputs/realtime_benchmark/tensorrt/multicam_pipeline.py`, 450 synchronized frame sets (3 subjC gloved sessions,
frames 100-249, 3 cameras each). Time per frame set from three BGR frames in memory to keypoints on the host.
**Not included: camera capture/USB transfer** (runs in the camera threads; the RealSense frames come as raw
pixels, no decoding).

| variant | latency median | p95 | FPS | where the time goes |
|---|---|---|---|---|
| old rule, one camera after the other (3 x fast pipeline) | 35.7 ms | 37.2 ms | 28 | 3 x (YOLO + WiLoR batch 2) |
| three cameras together, WiLoR on every view (5.6 crops) | 32.6 ms | 35.1 ms | 31 | YOLO x3 5.9, selection 4.3 (Python), WiLoR 22.3 (2 engine calls, max batch 4) |
| three cameras together, WiLoR on the 2 best views per hand (4.0 crops) | 25.6 ms | 28.2 ms | 39 | YOLO x3 6.2, selection 4.3, WiLoR 14.8 |

The cameras record at 15 fps, so all variants keep up with real time; 30 fps cameras would need the
best-two-views variant. Accuracy on the 2155 labeled hands of these frames: old rule 46 over 100 px, all views 2,
best two views 1 (it gives keypoints in two of three views per hand, which is enough to triangulate).

Possible speedups not done: a WiLoR engine with max batch 6 (one call instead of 4 + 2), the selection in
vectorized numpy (now 4.3 ms of Python), running YOLO for the next frame set while WiLoR works on the current one.
