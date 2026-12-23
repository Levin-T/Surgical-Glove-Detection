#!/bin/bash
# Runs the given variants one after another, each in its own process, with tegrastats in the background.
cd ~/Surgical-Glove-Detection
export PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib
D=outputs/realtime_benchmark/tensorrt
mkdir -p $D/results
for v in "$@"; do
  tegrastats --interval 200 --logfile $D/results/tegrastats_$v.log &
  T=$!
  .venv/bin/python $D/bench_trt.py $v > $D/results/$v.log 2>&1
  kill $T
done
