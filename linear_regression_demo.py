import numpy as np
from sklearn.model_selection import GroupKFold
from features.features import featurize, impute
from models.models import ridge, metrics

# 900 simulated insertions from 60 phantoms
meta, X1, X2 = featurize("data/main")
g = meta.phantom.to_numpy()
y1 = meta.boundary_true_mm.to_numpy()
y2 = meta.placement_error_mm.to_numpy()
tasks = {"Task 1, boundary depth": (X1, y1),
         "Task 2, placement error": (X2, y2)}

for name, (X, y) in tasks.items():
    print(name, f"({X.shape[1]} features)")
    pred = np.zeros(len(y))
    # outer loop: each fold tests on 12 phantoms it never saw
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
        a, b = impute(X.iloc[tr], X.iloc[te])
        m = ridge().fit(a, y[tr], groups=g[tr])   # inner CV picks alpha
        pred[te] = m.predict(b)
        alpha = m.best_params_["ridge__alpha"]
        mae = np.abs(y[te] - pred[te]).mean()
        print(f"  fold {k}  alpha {alpha:<6.4g} MAE {mae:.2f} mm")
    r = metrics(y, pred)
    print(f"  overall MAE {r['MAE']:.2f} mm, "
          f"within 1 mm {r['within_1']:.0%}")
