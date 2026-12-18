# DEPTH: Data-driven Estimation of Placement and Tissue Boundaries for Needle Insertion

Machine learning for a low-cost robotic intramuscular (IM) injection system. Using one ultrasound A-line, a load cell and needle-stage travel, we predict:

- **Task 1 – boundary depth:** how deep the fat–muscle boundary is, before the needle moves.
- **Task 2 – placement error:** how far the needle tip will end up from its target, so the robot can correct or abort.

All data come from a physics-based insertion simulator. Each of its 112 parameters is tied to a paper or datasheet, or flagged as an assumption.

Team CTRL — Nicholas Lee, Adam Gil, Wintana Araya · CMSI 5350 / EECE 5150 Machine Learning, Loyola Marymount University, Fall 2026.

## Results

Out-of-fold results on 900 simulated insertions from 60 people, using nested cross-validation grouped by person (each test fold holds people the model never saw).

| Task | Baseline | Random forest |
| --- | --- | --- |
| 1. Boundary depth MAE | 1.26 mm (echo-peak rule) | **0.59 mm** |
| 1. Estimates within ±0.5 mm | 23% | **80%** |
| 2. Placement error MAE | 0.88 mm (constant offset) | **0.56 mm** |
| 2. Placements correctable to ±1 mm | 88% | **91%** |

Key findings:

- Wrong or missed echoes are 6% of insertions but cause 44% of the forest's Task 1 error.
- Women with class II obesity are the worst-served group (1.78 mm MAE).
- Dwell force (residual force after the needle stops) carries most of the Task 2 signal.
- Accuracy collapses when sensor noise differs from training, in either direction (tested at 0.5×–4× noise).
- Our from-scratch NumPy random forest matches scikit-learn (prediction correlation 0.998).

![Results for both tasks](results/figures/results_both_tasks.png)

## Repository layout

```
simulator/                  physics-based insertion simulator
  simulate_insertions.py    generates insertions (A-line, force trace, stage travel, labels)
  params.py                 all 112 simulator parameters
  parameter_provenance.csv  value, unit, source and tag for every parameter
  parameter_provenance_references.csv
  configs/noise_*.json      noise scalings for the 0.5x / 1x / 2x / 4x test sets
  make_data.sh              generates every dataset used in the report
features/features.py        turns raw signals into the Task 1 (13) and Task 2 (15) feature tables
models/models.py            baselines, ridge regression and random forest with grouped tuning
models/random_forest.py     random forest written from scratch in NumPy
experiments/evaluate.py     nested grouped CV, error analysis, learning curve, noise test
experiments/random_forest_vs_sklearn.py   from-scratch forest vs. scikit-learn
figures/make_figures.py     all figures in the report
results/                    saved metrics (JSON), predictions, feature tables and figures
demo_model/                 two forests trained on all 900 insertions, for the web demo
streamlit_app.py            interactive web demo
train_demo_model.py         retrains the demo forests
linear_regression_demo.py   short ridge-regression walkthrough of both tasks
run_all.sh                  reproduces everything end to end
```

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/nicholaslee223/depth-needle-insertion.git
cd depth-needle-insertion
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

scikit-learn is pinned to 1.9.1 so that the saved demo models load correctly.

## Try the web demo

```bash
streamlit run streamlit_app.py
```

Describe a person (sex, BMI, age), pick an injection site and a noise level. The demo then simulates one insertion and compares the simple ultrasound rule, the trained random forests and the simulator's true answer. It uses the saved models in `demo_model/`, so you don't need to generate data first.

## Reproduce the results

```bash
bash run_all.sh
```

This takes about 17 minutes on a CPU and:

1. Generates the datasets into `data/`: about 2 minutes and 280 MB. Fixed seeds reproduce the same data byte for byte.
2. Runs the main experiments (`experiments/evaluate.py`).
3. Compares the from-scratch forest with scikit-learn (`experiments/random_forest_vs_sklearn.py`).
4. Rebuilds every figure (`figures/make_figures.py`).

Outputs are written to `results/`.

To run the steps one at a time:

```bash
bash simulator/make_data.sh
python3 -m experiments.evaluate
python3 -m experiments.random_forest_vs_sklearn
python3 -m figures.make_figures
```

Other scripts (both need `data/main` from `make_data.sh`):

```bash
python3 linear_regression_demo.py               # ridge regression walkthrough
python3 train_demo_model.py --data data/main    # retrain the demo models
```

## Data

| Set | People × sites | Insertions | Seed | Purpose |
| --- | --- | --- | --- | --- |
| `data/main` | 60 × 15 | 900 | 101 | Training and cross-validation |
| `data/test_{0.5,1,2,4}` | 20 × 15 each | 300 each | 202 | Noise stress test |

People are sampled with random sex, BMI from 18.5 to 40, and age from 20 to 65. Fat thickness comes from Sebro's (2022) sex-and-BMI regression. Only quantities a real robot could measure are used as features; true fat thickness and tip position are never model inputs.

## Limitations

- **Simulation only.** All results come from simulated insertions, and 30 of the 112 simulator parameters are assumptions. Nothing here has been validated on real tissue.
- **Not a medical device.** The models are not suitable for clinical use.

## License

MIT. See [LICENSE](LICENSE).
