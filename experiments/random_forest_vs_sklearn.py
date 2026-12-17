#!/usr/bin/env python3
"""
Teaching Track experiment: our from-scratch random forest (models/random_forest.py) vs scikit-learn's, against two
baselines from class (linear regression and a single decision tree), on two datasets.

  python -m experiments.random_forest_vs_sklearn      (from code_and_data, after experiments.evaluate; ~4 minutes)

Datasets
  insertions   Task 1 of our project: 900 simulated insertions, 13 ultrasound features, target = boundary depth (mm).
               Uses results/final_features_task1.csv, so run experiments.evaluate first. 5-fold CV split by phantom.
  diabetes     scikit-learn's built-in diabetes data (Efron et al. 2004): 442 real patients, 10 features,
               target = disease progression after one year. 5-fold shuffled CV.

Output
  results/teaching_results.json   scores of all four models on both datasets, test error after each added tree,
                                  max_features sensitivity, and the 1-D toy example (plotted by figures/make_figures.py)
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.tree import DecisionTreeRegressor

from models.random_forest import RandomForest, RegressionTree

ROOT = Path(__file__).resolve().parents[1]
N_TREES, MAX_FEATURES = 100, 0.33          # same settings for both forests


def datasets():
    """Load both datasets with their CV folds: insertions split by phantom, diabetes shuffled 5-fold."""
    X = pd.read_csv("results/final_features_task1.csv")
    groups = X.pop("phantom").to_numpy()
    y = pd.read_csv("results/final_predictions.csv").boundary_true_mm.to_numpy()
    folds_ins = list(GroupKFold(5).split(X, y, groups))
    d = load_diabetes()
    folds_dia = list(KFold(5, shuffle=True, random_state=0).split(d.data))
    return {"insertions": (X, y, folds_ins, "boundary depth (mm)"),
            "diabetes": (pd.DataFrame(d.data, columns=d.feature_names), d.target, folds_dia, "progression score")}


def fill(Xtr, Xte):
    """Fill missing values with the training medians and return plain NumPy arrays."""
    med = Xtr.median()
    return Xtr.fillna(med).to_numpy(float), Xte.fillna(med).to_numpy(float)


def scores(y, p):
    """MAE, RMSE and R2 of predictions p against targets y."""
    e = y - p
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                R2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def compare(name, X, y, folds):
    """Out-of-fold predictions of all four models, plus test error after each added tree."""
    pred = {k: np.zeros(len(y)) for k in ("linear", "tree", "ours", "sklearn")}
    fit_s = {k: 0.0 for k in pred}
    curve = {"ours": np.zeros(N_TREES), "sklearn": np.zeros(N_TREES)}
    oob = []
    for k, (tr, te) in enumerate(folds):
        a, b = fill(X.iloc[tr], X.iloc[te])
        models = {"linear": LinearRegression(), "tree": DecisionTreeRegressor(random_state=k),
                  "ours": RandomForest(N_TREES, MAX_FEATURES, random_state=k),
                  "sklearn": RandomForestRegressor(N_TREES, max_features=MAX_FEATURES, random_state=k, n_jobs=1)}
        for m, model in models.items():
            t0 = time.perf_counter()
            model.fit(a, y[tr])
            fit_s[m] += time.perf_counter() - t0
            pred[m][te] = model.predict(b)
        # error as trees are added: running mean of the per-tree predictions
        for m, trees in (("ours", models["ours"].trees_), ("sklearn", models["sklearn"].estimators_)):
            per_tree = np.array([t.predict(b) for t in trees])
            run = np.cumsum(per_tree, axis=0) / np.arange(1, N_TREES + 1)[:, None]
            curve[m] += np.abs(run - y[te]).sum(axis=1)
        oob.append(np.nanmean(np.abs(models["ours"].oob_prediction_ - y[tr])))
    out = {m: scores(y, p) | {"fit_seconds": fit_s[m] / len(folds)} for m, p in pred.items()}
    out["agreement"] = dict(corr=float(np.corrcoef(pred["ours"], pred["sklearn"])[0, 1]),
                            mean_abs_diff=float(np.abs(pred["ours"] - pred["sklearn"]).mean()))
    out["ours_oob_MAE"] = float(np.mean(oob))
    out["trees_curve_MAE"] = {m: (c / len(y)).tolist() for m, c in curve.items()}
    out["n"], out["d"] = int(len(y)), int(X.shape[1])
    return out


def max_features_sweep(X, y, folds, values=(0.1, 0.33, 0.6, 1.0)):
    """Test MAE of our forest for each max_features value (fraction of features tried per split)."""
    res = {}
    for v in values:
        p = np.zeros(len(y))
        for k, (tr, te) in enumerate(folds):
            a, b = fill(X.iloc[tr], X.iloc[te])
            p[te] = RandomForest(N_TREES, v, random_state=k).fit(a, y[tr]).predict(b)
        res[str(v)] = float(np.abs(y - p).mean())
    return res


def toy_example():
    """1-D worked example: a single deep tree memorizes noise; averaging 100 bootstrapped trees smooths it."""
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 10, 60))
    y = np.sin(x) + rng.normal(0, 0.35, 60)
    xx = np.linspace(0, 10, 500)
    tree = RegressionTree().fit(x[:, None], y)
    forest = RandomForest(100, 1.0, random_state=0).fit(x[:, None], y)       # 1 feature: plain bagging
    xt = np.linspace(0, 10, 2000)[:, None]
    return dict(x=x.tolist(), y=y.tolist(), grid=xx.tolist(),
                tree=tree.predict(xx[:, None]).tolist(), forest=forest.predict(xx[:, None]).tolist(),
                three_trees=[t.predict(xx[:, None]).tolist() for t in forest.trees_[:3]],
                tree_MSE_vs_truth=float(np.mean((tree.predict(xt) - np.sin(xt[:, 0])) ** 2)),
                forest_MSE_vs_truth=float(np.mean((forest.predict(xt) - np.sin(xt[:, 0])) ** 2)))


def main():
    """Run the toy example and both dataset comparisons, save results/teaching_results.json, print a summary."""
    os.chdir(ROOT)
    R = {"settings": dict(n_estimators=N_TREES, max_features=MAX_FEATURES, min_samples_leaf=1, max_depth=None)}
    R["toy"] = toy_example()
    for name, (X, y, folds, unit) in datasets().items():
        R[name] = compare(name, X, y, folds)
        R[name]["max_features_MAE_ours"] = max_features_sweep(X, y, folds)
        R[name]["unit"] = unit
        r = R[name]
        print(f"{name}: n={r['n']} d={r['d']}")
        for m in ("linear", "tree", "ours", "sklearn"):
            print(f"  {m:8s} MAE {r[m]['MAE']:.3f}  RMSE {r[m]['RMSE']:.3f}  R2 {r[m]['R2']:+.3f}  "
                  f"fit {r[m]['fit_seconds']:.2f} s")
        print("  ours vs sklearn:", r["agreement"], " OOB MAE (ours):", round(r["ours_oob_MAE"], 3))
        print("  max_features:", r["max_features_MAE_ours"])
    json.dump(R, open("results/teaching_results.json", "w"), indent=1)
    print("wrote results/teaching_results.json")


if __name__ == "__main__":
    main()
