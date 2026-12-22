#!/bin/bash
# Final fast_pipeline runs: all variants for FP16 and FP8, plus the frame graph without the anti-alias blur.
cd ~/Surgical-Glove-Detection
export PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib
D=outputs/realtime_benchmark/tensorrt
for e in full_fp16 full_fp8; do
  .venv/bin/python $D/fast_pipeline.py $e.engine > $D/results/fast_$e.log 2>&1
  WILOR_BLUR=0 .venv/bin/python $D/fast_pipeline.py $e.engine frame_graph graph_pipelined > $D/results/fast_${e}_noblur.log 2>&1
done
