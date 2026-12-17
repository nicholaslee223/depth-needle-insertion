"""
The two model families and the metrics.

  ridge()   linear regression with an L2 penalty; alpha tuned by grouped 3-fold CV
  forest()  random forest of 150 trees; depth, leaf size and features per split tuned by grouped 3-fold CV

Both are wrapped in GridSearchCV so they tune themselves on the training phantoms they are given
(the inner loop of nested cross-validation). Pass groups=<phantom id> to .fit().
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_TREES = 150


def ridge():
    """Linear regression with an L2 penalty. Tries 13 values of alpha and keeps the one with the lowest
    inner-CV MAE. Features are standardized first so one alpha treats every feature the same."""
    pipe = make_pipeline(StandardScaler(), Ridge())   # y = w·x + b
    grid = {"ridge__alpha": np.logspace(-3, 3, 13)}   # alpha 0.001 to 1000
    return GridSearchCV(pipe, grid, cv=GroupKFold(3),
                        scoring="neg_mean_absolute_error")


def forest():
    """Random forest of 150 trees. Tunes tree depth, leaf size and the fraction of features tried per split
    (27 combinations) by grouped inner CV."""
    grid = {"max_depth": [None, 10, 5], "min_samples_leaf": [1, 3, 10], "max_features": [0.33, 0.6, 1.0]}
    return GridSearchCV(RandomForestRegressor(n_estimators=N_TREES, random_state=0, n_jobs=-1), grid,
                        cv=GroupKFold(3), scoring="neg_mean_absolute_error")


def metrics(y, p):
    """Scores used everywhere in the report: MAE, RMSE, R2, and the share of predictions within 0.5 and 1 mm."""
    e = np.abs(y - p)
    return dict(MAE=float(e.mean()), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=float(r2_score(y, p)),
                within_0p5=float((e <= 0.5).mean()), within_1=float((e <= 1.0).mean()), n=int(len(y)))
