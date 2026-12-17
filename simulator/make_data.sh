#!/bin/bash
# Generate every dataset used in the report (about 2 minutes, about 280 MB).
# Run from anywhere; data lands in code_and_data/data/. Same seeds = same data, byte for byte.
set -e
cd "$(dirname "$0")/.."
SIM=simulator/simulate_insertions.py

# Training set: 60 random phantoms (sex, BMI 18.5-40, age 20-65) x all 15 insertion sites = 900 insertions
python3 $SIM --seed 101 --random-phantoms 60 --out data/main &

# Noise test sets: 20 new phantoms x 15 sites, with every noise and error source scaled 0.5x, 1x, 2x, 4x
for k in 0.5 1 2 4; do
  python3 $SIM --seed 202 --random-phantoms 20 --override simulator/configs/noise_$k.json --out data/test_$k &
done
wait
echo "datasets written to data/"
