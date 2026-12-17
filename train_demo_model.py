"""
Trains the two random forests the web demo uses and saves them to demo_model/.

  python train_demo_model.py --data data/main     (after simulator/make_data.sh)

Same features and the same hyperparameter search as the course project (experiments/evaluate.py), fit on
all 900 simulated insertions instead of inside cross-validation, since the app predicts for new people.
"""
import argparse
import json

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold

from features.features import featurize

GRID = {"max_depth": [None, 10, 5], "min_samples_leaf": [1, 3, 10], "max_features": [0.33, 0.6, 1.0]}


def tune(X, y, groups):
    """Grouped 3-fold search over the 27 forest settings, then refit the best one on all the data."""
    search = GridSearchCV(RandomForestRegressor(n_estimators=150, random_state=0, n_jobs=-1), GRID,
                          cv=GroupKFold(3), scoring="neg_mean_absolute_error")
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    meta, X1, X2 = featurize(args.data)
    med1, med2 = X1.median(), X2.median()                   # used to fill a missing echo at prediction time
    g = meta.phantom.to_numpy()
    f1, p1 = tune(X1.fillna(med1), meta.boundary_true_mm.to_numpy(), g)
    f2, p2 = tune(X2.fillna(med2), meta.placement_error_mm.to_numpy(), g)
    joblib.dump(f1, "demo_model/forest_task1.joblib", compress=3)
    joblib.dump(f2, "demo_model/forest_task2.joblib", compress=3)
    info = dict(features_task1=list(X1.columns), features_task2=list(X2.columns),
                medians_task1=med1.to_dict(), medians_task2=med2.to_dict(),
                params_task1=p1, params_task2=p2,
                trained_on=f"{len(meta)} insertions, {meta.phantom.nunique()} phantoms")
    json.dump(info, open("demo_model/model_info.json", "w"), indent=1, default=str)
    print("task 1", p1, "\ntask 2", p2)


if __name__ == "__main__":
    main()
