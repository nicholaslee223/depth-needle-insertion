# DEPTH: Data-driven Estimation of Placement and Tissue Boundaries for Needle Insertion

**Live demo:** [TODO: Streamlit app link]

Team CTRL (Nicholas Lee, Adam Gil, Wintana Araya), CMSI 5350 Machine Learning, Loyola Marymount University, Fall 2026.
Released under the MIT License. All data is simulated; this is a course project and not a medical device.

We predict two numbers, in millimeters, from simulated needle-insertion signals:

- **Task 1:** depth of the fat-muscle boundary, from the ultrasound A-line only.
- **Task 2:** how far the needle tip lands from its target (placement error), from ultrasound + force + needle travel.

**Application Track:** all data comes from a physics-based simulator (`simulator/`), so the labels are exact. Models
are linear (ridge) regression and a random forest, evaluated with nested cross-validation split by phantom
(`experiments/evaluate.py`).

**Teaching Track:** we teach random forests. `models/random_forest.py` is our own implementation (NumPy only), and
`experiments/random_forest_vs_sklearn.py` checks it against scikit-learn's on two datasets: our insertion data and
scikit-learn's built-in diabetes data (442 real patients, Efron et al. 2004), against linear regression and a single
decision tree.

## Web demo

`streamlit_app.py` lets you describe a person (sex, BMI, age), pick an insertion site and a sensor noise level, and
see one simulated insertion: the ultrasound A-line, the needle force, and the simple rule, our random forest and the
true value side by side. Run it locally with

```bash
streamlit run streamlit_app.py
```

The forests it loads (`demo_model/`) are trained on all 900 insertions with the same features and tuning as the
experiments. Rebuild them with `python train_demo_model.py --data data/main` after generating the data.

## Requirements

- Python 3.11 or newer (tested on 3.13)
- Packages in `requirements.txt`: numpy, scipy, pandas, scikit-learn, matplotlib, joblib, streamlit
- CPU only, no GPU. About 300 MB of free disk for the generated data. The full run takes about 17 minutes.

## Setup

```bash
git clone https://github.com/<your-username>/depth-needle-insertion.git
cd depth-needle-insertion
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root.

## Data

The data is **generated, not downloaded**. It is about 280 MB, too big for GitHub, so the repo holds the simulator
and one script that rebuilds it. The simulator uses fixed seeds, so everyone gets the same data byte for byte.

```bash
bash simulator/make_data.sh        # about 1 minute; writes data/main and data/test_{0.5,1,2,4}
```

On Windows without bash (Git Bash or WSL both work), run the same five commands directly:

```
python simulator/simulate_insertions.py --seed 101 --random-phantoms 60 --out data/main
python simulator/simulate_insertions.py --seed 202 --random-phantoms 20 --override simulator/configs/noise_0.5.json --out data/test_0.5
python simulator/simulate_insertions.py --seed 202 --random-phantoms 20 --override simulator/configs/noise_1.json --out data/test_1
python simulator/simulate_insertions.py --seed 202 --random-phantoms 20 --override simulator/configs/noise_2.json --out data/test_2
python simulator/simulate_insertions.py --seed 202 --random-phantoms 20 --override simulator/configs/noise_4.json --out data/test_4
```

| Folder | What it is | Size |
|---|---|---|
| `data/main` | Training set: 60 simulated people x 15 insertion sites = 900 insertions (seed 101) | 121 MB |
| `data/test_k` | Noise test: 20 new people x 15 sites, every noise and error source scaled by k (seed 202) | 40 MB each |

Each folder has `episodes.csv` (one row per insertion: labels and summary values), `phantoms.csv` (one row per
simulated person), `dataset.npz` (raw A-lines, force and needle-travel arrays) and `parameter_provenance.csv`.

How one insertion is simulated (`simulator/simulate_insertions.py`):

1. **Person:** random sex, BMI 18.5 to 40, age 20 to 65.
2. **Tissue layers:** 2 mm skin; fat thickness from a published regression on 386 shoulder scans (Sebro 2022); muscle below.
3. **Ultrasound:** a 5 MHz pulse echoes off each layer boundary, with each layer's sound speed and attenuation,
   plus speckle and receiver noise.
4. **Needle force:** the tissue bends like a spring until the skin punctures (about 0.84 N), then the force is
   cutting at the tip plus friction along the shaft (Okamura 2004; Khadem 2016).
5. **Record:** inputs (A-line, force, needle travel) and labels (true boundary depth, true placement error).

There are no model checkpoints to download. Every model trains from scratch in step 2 of How to Run, and
the saved outputs in `results/` let you check the numbers without rerunning anything. The only configuration
files are the noise multipliers in `simulator/configs/`.

Every one of the 112 simulator parameters is listed in `simulator/params.py` with its value, source and a tag:
82 come from a datasheet, a paper, a formula or a protocol setting, and 30 are flagged as assumptions
(`simulator/parameter_provenance.csv`, references in `simulator/parameter_provenance_references.csv`).

## How to Run

One command runs everything:

```bash
bash run_all.sh
```

Or step by step:

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Generate data | `bash simulator/make_data.sh` | 1 min | `data/` |
| 2. Features, models, all experiments (Application Track) | `python3 -m experiments.evaluate` | 10 min | `results/final_results.json`, `results/final_predictions.csv`, `results/final_features_task{1,2}.csv` |
| 3. Our random forest vs scikit-learn (Teaching Track) | `python3 -m experiments.random_forest_vs_sklearn` | 4 min | `results/teaching_results.json` |
| 4. Figures | `python3 -m figures.make_figures` | 20 s | `results/figures/*.png` |
| 5. Linear regression demo (optional) | `python3 linear_regression_demo.py` | 4 min | prints the alpha and MAE of each fold, then Task 1 MAE 1.22 mm and Task 2 75% within 1 mm |

Step 2 prints a summary. These are the numbers in our report and presentation (all on phantoms the model never
saw in training):

| | MAE (mm) | RMSE (mm) | R² | Within ±0.5 mm | Within ±1 mm |
|---|---|---|---|---|---|
| Task 1, echo-peak rule (baseline) | 1.26 | 2.94 | 0.78 | 23% | |
| Task 1, linear (echo only) | 1.19 | 2.79 | 0.80 | 38% | |
| Task 1, random forest | **0.59** | 1.73 | 0.92 | **80%** | |
| Task 2, constant offset (baseline) | 0.88 | 2.74 | -0.02 | 66% | 88% |
| Task 2, linear (ridge) | 0.94 | 2.13 | 0.38 | 48% | 75% |
| Task 2, random forest | **0.56** | 1.59 | 0.66 | 82% | **91%** |

Step 3 prints the Teaching Track comparison (same settings for both forests: 100 trees, max_features 0.33):

| Test MAE | Linear regression | One decision tree | Our random forest | scikit-learn random forest |
|---|---|---|---|---|
| Insertions, boundary depth (mm) | 1.22 | 0.74 | **0.70** | 0.70 |
| Diabetes, progression score | **44.3** | 67.2 | 46.8 | 46.9 |

Our forest's predictions correlate 0.998 with scikit-learn's on the insertion data and 0.987 on diabetes. It is about
27 times slower to train, since it is pure Python/NumPy.

Other results in `final_results.json`: the learning curve over 6 to 48 training phantoms (`learning_curve_t1`),
the noise test (`noise_sweep`), error by sex and BMI class (`subgroups`), the chosen hyperparameters for every fold
(`hyperparameters`) and permutation importance for Task 2 (`task2_permutation_importance_mm`).

## File Structure

```
depth-needle-insertion/
├── README.md
├── LICENSE                          MIT
├── streamlit_app.py                 the web demo
├── train_demo_model.py              trains the two forests in demo_model/
├── demo_model/                      the trained forests the demo loads
├── requirements.txt
├── run_all.sh                       runs steps 1 to 4 of How to Run in order
├── linear_regression_demo.py        optional: our ridge model with its per-fold output (slide 7 terminal)
├── simulator/                       DATA GENERATION
│   ├── make_data.sh                 builds every dataset (fixed seeds)
│   ├── simulate_insertions.py       the physics simulator: phantoms, ultrasound, needle force, labels
│   ├── params.py                    all 112 parameters with value, unit, source and tag
│   ├── parameter_provenance*.csv    the same table and its references, as CSV
│   └── configs/noise_*.json         noise multipliers for the noise test
├── features/
│   └── features.py                  DATA PROCESSING: raw signals -> 13 (Task 1) and 15 (Task 2) features
├── models/
│   ├── models.py                    MODELS: ridge and random forest (each tuned by grouped CV), metrics
│   └── random_forest.py             our own random forest (CART trees, bootstrap, random features, OOB)
├── experiments/
│   ├── evaluate.py                  EXPERIMENTS: nested grouped CV, baselines, error analysis,
│   │                                learning curve, noise test -> results/
│   └── random_forest_vs_sklearn.py  Teaching Track: our forest vs scikit-learn on 2 datasets
├── figures/
│   └── make_figures.py              every figure, from data/ and results/
├── results/                         saved outputs (committed so results can be checked without rerunning)
│   ├── final_results.json, teaching_results.json
│   ├── final_predictions.csv
│   ├── final_features_task1.csv, final_features_task2.csv
│   └── figures/
└── data/                            generated by make_data.sh (not committed, see .gitignore)
```

## Sources

Every one of the simulator's 112 parameters is listed with its source in `simulator/params.py`; the full reference
list is `simulator/parameter_provenance_references.csv`. The main ones:

- R. Sebro, "Statistical estimation of deltoid subcutaneous fat pad thickness: Implications for needle length for
  vaccination," *Sci. Rep.*, vol. 12, art. 1069, 2022.
- G. A. Poland et al., "Determination of deltoid fat pad thickness: Implications for needle length in adult
  immunization," *JAMA*, vol. 277, no. 21, pp. 1709-1711, 1997.
- A. Laurent et al., "Echographic measurement of skin thickness in adults by high frequency ultrasound to assess the
  appropriate microneedle length for intradermal delivery of vaccines," *Vaccine*, vol. 25, no. 34, pp. 6423-6430, 2007.
- A. M. Okamura, C. Simone, and M. D. O'Leary, "Force modeling for needle insertion into soft tissue," *IEEE Trans.
  Biomed. Eng.*, vol. 51, no. 10, pp. 1707-1716, 2004.
- M. Khadem et al., "Mechanics of tissue cutting during needle insertion in biological tissue," *IEEE Robot. Autom.
  Lett.*, vol. 1, no. 2, pp. 800-807, 2016.
- L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5-32, 2001.
- B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," *Ann. Statist.*, vol. 32, no. 2,
  pp. 407-499, 2004 (the diabetes dataset, loaded through scikit-learn).
- F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011.

No code was borrowed from other projects. The team wrote the code with help from an AI assistant (Claude), and
reviewed and ran everything it produced.

## License

MIT. See `LICENSE`.
