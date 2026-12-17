#!/bin/bash
# Reproduce everything in the report: data -> features + models + experiments -> figures (about 17 minutes)
set -e
cd "$(dirname "$0")"
bash simulator/make_data.sh
python3 -m experiments.evaluate
python3 -m experiments.random_forest_vs_sklearn
python3 -m figures.make_figures
