#!/bin/bash
# fast_pipeline.py for each given WiLoR engine, one after another.
cd ~/Surgical-Glove-Detection
export PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib
for e in "$@"; do
  .venv/bin/python outputs/realtime_benchmark/tensorrt/fast_pipeline.py $e > outputs/realtime_benchmark/tensorrt/results/fast_${e%.engine}.log 2>&1
done
