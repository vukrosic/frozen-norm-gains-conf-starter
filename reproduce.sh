#!/bin/sh
# Main protocol: 9 runs of 3-11 s each on CPU (width 128 takes about 10 s) (119,136 to 1,066,368 parameters, 200 steps).
# Width 32 and 64: gains trained at gain lr 0.1 beat frozen gains by 0.14 and 0.13 loss.
# Width 128: frozen gains match the best trained gains (0.003 apart).
# Width 64 with only the final gain trained recovers 55% of the cost.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
