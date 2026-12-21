#!/bin/bash
# The whole experiment on the Jetson: finetune, then test-subject evaluation of the pretrained and the finetuned model.
# Usage (from the project folder): nohup bash training/run_all.sh lora_r16 > outputs/wilor_lora/lora_r16.log 2>&1 &
set -e
RUN=${1:-lora_r16}
export PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD
PY=.venv/bin/python
$PY -m training.train --run "$RUN"
$PY -m training.evaluate run --model baseline
$PY -m training.evaluate run --model "$RUN"
$PY -m training.evaluate report --model baseline > outputs/wilor_lora/eval/baseline_report.txt
$PY -m training.evaluate report --model "$RUN" > "outputs/wilor_lora/eval/${RUN}_report.txt"
echo "all done"
