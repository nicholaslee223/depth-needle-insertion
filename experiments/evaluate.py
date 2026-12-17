#!/usr/bin/env python3
"""
Runs every experiment in the final report and writes the results.

  python -m experiments.evaluate        (from the code_and_data folder, after simulator/make_data.sh)

Steps
  1. Build features for the 900 training insertions (60 phantoms x 15 sites).
  2. Nested cross-validation, split by phantom: 5 outer folds (each tests on 12 unseen phantoms),
     3 inner folds on the training phantoms to tune hyperparameters. Baselines: echo-peak rule (Task 1),
     constant offset (Task 2).
  3. Error analysis: missed echoes, error by fat thickness and by sex x BMI class, permutation importance.
  4. Learning curve over the number of training phantoms (6 to 48).
  5. Noise test: train on all 60 phantoms, test on 20 new phantoms at 0.5x, 1x, 2x, 4x noise.

Outputs (results/)
  final_results.json         every metric in the report
  final_predictions.csv      out-of-fold prediction of every model for every insertion
  final_features_task1.csv   the feature matrices
  final_features_task2.csv
Runtime: about 10 minutes on a laptop CPU.
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

from features.features import featurize, impute
from models.models import N_TREES, forest, metrics, ridge

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SEX_BMI = ["M lean", "M overweight", "M obese_1", "M obese_2", "F lean", "F overweight", "F obese_1", "F obese_2"]


def nested_cv(meta, X1, X2):
    """Outer 5-fold split by phantom; inner 3-fold (also by phantom) tunes each model on training phantoms only."""
    y1, y2, g = meta.boundary_true_mm.to_numpy(), meta.placement_error_mm.to_numpy(), meta.phantom.to_numpy()
    P1 = {k: np.zeros(len(meta)) for k in ("rule", "linear_echo", "linear_all", "forest")}
    P2 = {k: np.zeros(len(meta)) for k in ("as_designed", "offset", "linear", "tree", "forest")}
    fold = np.zeros(len(meta), int)
    chosen, imp = [], []
    for k, (tr, te) in enumerate(GroupKFold(5).split(X1, y1, g)):   # tr = 48 phantoms, te = 12 unseen ones
        fold[te] = k
        # ---- Task 1: boundary depth from ultrasound
        a, b = impute(X1.iloc[tr], X1.iloc[te])
        P1["rule"][te] = X1.rule_est_mm.iloc[te]                    # baseline: the echo-peak rule as is
        lin = LinearRegression().fit(a[["rule_est_mm"]], y1[tr])
        P1["linear_echo"][te] = lin.predict(b[["rule_est_mm"]])
        m = ridge().fit(a, y1[tr], groups=g[tr]); P1["linear_all"][te] = m.predict(b)
        f = forest().fit(a, y1[tr], groups=g[tr]); P1["forest"][te] = f.predict(b)
        chosen.append(dict(fold=k, task=1, ridge_alpha=m.best_params_["ridge__alpha"], **f.best_params_))

        # ---- Task 2: placement error from ultrasound + force + travel ("as_designed" stays 0 = no correction)
        a, b = impute(X2.iloc[tr], X2.iloc[te])
        P2["offset"][te] = np.median(y2[tr])                        # baseline: one fixed offset from training
        m = ridge().fit(a, y2[tr], groups=g[tr]); P2["linear"][te] = m.predict(b)
        f = forest().fit(a, y2[tr], groups=g[tr]); P2["forest"][te] = f.predict(b)
        P2["tree"][te] = DecisionTreeRegressor(random_state=0).fit(a, y2[tr]).predict(b)
        chosen.append(dict(fold=k, task=2, ridge_alpha=m.best_params_["ridge__alpha"], **f.best_params_))
        # which Task 2 features the forest relies on: MAE increase when each one is shuffled
        pi = permutation_importance(f.best_estimator_, b, y2[te], scoring="neg_mean_absolute_error",
                                    n_repeats=10, random_state=0)
        imp.append(pd.Series(pi.importances_mean, index=X2.columns))
    return P1, P2, fold, pd.DataFrame(chosen), pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)


def learning_curve(meta, X1, sizes=(6, 12, 24, 36, 48), reps=3):
    """Train on n phantoms drawn from each outer training split, test on that fold's unseen phantoms."""
    y1, g = meta.boundary_true_mm.to_numpy(), meta.phantom.to_numpy()
    out = {n: {"forest": [], "linear": [], "rule": []} for n in sizes}
    for tr, te in GroupKFold(5).split(X1, y1, g):
        phs = np.unique(g[tr])
        for n in sizes:
            for r in range(reps if n < len(phs) else 1):
                pick = np.random.default_rng(100 * n + r).choice(phs, n, replace=False)
                sub = tr[np.isin(g[tr], pick)]
                a, b = impute(X1.iloc[sub], X1.iloc[te])
                f = RandomForestRegressor(n_estimators=N_TREES, random_state=0, n_jobs=-1).fit(a, y1[sub])
                lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(a, y1[sub])
                out[n]["forest"].append(mean_absolute_error(y1[te], f.predict(b)))
                out[n]["linear"].append(mean_absolute_error(y1[te], lin.predict(b)))
                out[n]["rule"].append(mean_absolute_error(y1[te], X1.rule_est_mm.iloc[te]))
    return {n: {k: float(np.mean(v)) for k, v in m.items()} for n, m in out.items()}


def noise_sweep(meta, X1, X2, levels=("0.5", "1", "2", "4")):
    """Tune on all 60 phantoms at nominal noise, test on 20 new phantoms at each noise level."""
    y1, y2, g = meta.boundary_true_mm.to_numpy(), meta.placement_error_mm.to_numpy(), meta.phantom.to_numpy()
    f1 = forest().fit(X1.fillna(X1.median()), y1, groups=g).best_estimator_
    f2 = forest().fit(X2.fillna(X2.median()), y2, groups=g).best_estimator_
    res = {}
    for k in levels:
        mt, T1, T2 = featurize(f"data/test_{k}")
        a1, a2 = T1.fillna(X1.median()), T2.fillna(X2.median())
        res[k] = dict(t1_forest=mean_absolute_error(mt.boundary_true_mm, f1.predict(a1)),
                      t1_rule=mean_absolute_error(mt.boundary_true_mm, T1.rule_est_mm),
                      t2_forest=mean_absolute_error(mt.placement_error_mm, f2.predict(a2)),
                      t2_offset=mean_absolute_error(mt.placement_error_mm, np.full(len(mt), np.median(y2))),
                      echo_found=float(mt.us_detected.mean()))
    return res


def main():
    """Run every experiment, save results/, and print the summary tables."""
    os.chdir(ROOT)
    os.makedirs("results", exist_ok=True)
    meta, X1, X2 = featurize("data/main")
    y1, y2 = meta.boundary_true_mm.to_numpy(), meta.placement_error_mm.to_numpy()
    print(f"{len(meta)} insertions, {meta.phantom.nunique()} phantoms; Task 1 {X1.shape[1]} features, "
          f"Task 2 {X2.shape[1]} features")
    P1, P2, fold, chosen, imp = nested_cv(meta, X1, X2)

    R = {"dataset": dict(insertions=len(meta), phantoms=int(meta.phantom.nunique()),
                         per_phantom=int(len(meta) / meta.phantom.nunique()),
                         boundary_mean=float(y1.mean()), boundary_min=float(y1.min()), boundary_max=float(y1.max()),
                         fat_min=float(meta.fat_true_mm.min()), fat_max=float(meta.fat_true_mm.max()),
                         echo_missed=int((~meta.us_detected.astype(bool)).sum()),
                         error_mean=float(y2.mean()), error_median=float(np.median(y2)), error_sd=float(y2.std()),
                         n_features_t1=int(X1.shape[1]), n_features_t2=int(X2.shape[1]),
                         features_t1=list(X1.columns), features_t2=list(X2.columns))}
    R["task1"] = {k: metrics(y1, p) for k, p in P1.items()}
    R["task2"] = {k: metrics(y2, p) for k, p in P2.items()}
    R["task2_corrected_within_1"] = {k: float((np.abs(y2 - p) <= 1).mean()) for k, p in P2.items()}
    R["hyperparameters"] = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                         for r in chosen.to_dict("records")]      # max_depth None = unlimited
    R["task2_permutation_importance_mm"] = imp.round(4).to_dict()

    # echo-only line fitted on all 900 insertions, for the linear regression figure
    lin = LinearRegression().fit(X1[["rule_est_mm"]], y1)
    R["linear_echo_fit"] = dict(slope=float(lin.coef_[0]), intercept=float(lin.intercept_))

    # ---- error analysis: missed echoes, error by fat thickness and by sex x BMI class
    found = meta.us_detected.astype(bool).to_numpy()
    e_rule, e_for = np.abs(y1 - P1["rule"]), np.abs(y1 - P1["forest"])
    R["error_analysis"] = dict(
        mae_found=dict(rule=float(e_rule[found].mean()), forest=float(e_for[found].mean())),
        mae_missed=dict(rule=float(e_rule[~found].mean()) if (~found).any() else None,
                        forest=float(e_for[~found].mean()) if (~found).any() else None),
        missed_share_of_rows=float((~found).mean()), missed_share_of_forest_error=float(e_for[~found].sum() / e_for.sum()))
    bins = [0, 10, 15, 20, 25, 99]
    lab = ["<10", "10-15", "15-20", "20-25", "25+"]
    fb = pd.cut(meta.fat_true_mm, bins, labels=lab)
    R["echo_found_by_fat"] = {l: float(found[fb == l].mean()) for l in lab}
    grp = meta.sex + " " + meta.body_type
    R["subgroups"] = {s: dict(n=int((grp == s).sum()), rule=float(e_rule[grp == s].mean()),
                              forest=float(e_for[grp == s].mean()), echo_found=float(found[grp == s].mean()),
                              fat_mean=float(meta.fat_true_mm[grp == s].mean()))
                      for s in SEX_BMI if (grp == s).any()}

    # a depth-2 tree on Task 2, printed to show the forest's first splits in readable form
    tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X2.fillna(X2.median()), y2)
    R["tree_depth2_task2"] = export_text(tree, feature_names=list(X2.columns), decimals=2)
    R["learning_curve_t1"] = learning_curve(meta, X1)
    R["noise_sweep"] = noise_sweep(meta, X1, X2)

    # ---- save everything
    pred = meta[["episode", "phantom", "sex", "body_type", "bmi", "fat_true_mm", "boundary_true_mm",
                 "placement_error_mm", "us_detected"]].copy()
    pred["fold"] = fold
    for k, p in P1.items():
        pred[f"t1_{k}"] = p
    for k, p in P2.items():
        pred[f"t2_{k}"] = p
    pred.to_csv("results/final_predictions.csv", index=False)
    X1.assign(phantom=meta.phantom).to_csv("results/final_features_task1.csv", index=False)
    X2.assign(phantom=meta.phantom).to_csv("results/final_features_task2.csv", index=False)
    json.dump(R, open("results/final_results.json", "w"), indent=1)

    for t in ("task1", "task2"):
        print(t)
        for k, m in R[t].items():
            print(f"  {k:12s} MAE {m['MAE']:.2f}  RMSE {m['RMSE']:.2f}  R2 {m['R2']:+.2f}  "
                  f"<=0.5 {m['within_0p5']:.0%}  <=1 {m['within_1']:.0%}")
    print("top Task 2 features (MAE increase when shuffled, mm):", imp.head(4).round(3).to_dict())
    print("echo-only linear fit:", R["linear_echo_fit"])
    print("error analysis:", R["error_analysis"])
    print("learning curve:", R["learning_curve_t1"])
    print("noise:", R["noise_sweep"])
    print(R["tree_depth2_task2"])


if __name__ == "__main__":
    main()
