#!/usr/bin/env bash
set -euo pipefail

python data/prepare_data.py && python eval/benchmark.py --mode baseline && python train/train_qlora.py && python eval/benchmark.py --mode finetuned
