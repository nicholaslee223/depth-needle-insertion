"""
A random forest for regression, written from scratch with NumPy only (Teaching Track implementation).

Two pieces:
  RegressionTree   CART: grows a binary tree greedily. At each node it tries every feature (or a random subset of
                   them) and every threshold, and keeps the split that most reduces the sum of squared errors (SSE).
                   A leaf predicts the mean of its training targets.
  RandomForest     Bagging + random features (Breiman 2001). Each tree trains on a bootstrap sample (n rows drawn
                   with replacement) and looks at only max_features randomly chosen features at each split.
                   The forest predicts the average of its trees. Rows a tree never saw ("out of bag", about 37%)
                   give a free validation estimate: the OOB error.

Hyperparameters mirror scikit-learn's RandomForestRegressor so the two can be compared one to one:
  n_estimators, max_features (fraction of features per split), max_depth, min_samples_leaf, bootstrap.
"""
import numpy as np


class RegressionTree:
    """One CART regression tree. max_features limits how many random features each split may try."""
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, rng=None):
        self.max_depth = max_depth if max_depth is not None else np.inf
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features          # number of features tried at each split (None = all)
        self.rng = rng if rng is not None else np.random.default_rng()

    # ------------------------------------------------------------------------------------------ fitting
    def fit(self, X, y):
        """Grow the tree on X (rows x features) and targets y."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        # Flat arrays describe the tree: node i splits on feature[i] at threshold[i]; leaves have feature -1.
        self.feature, self.threshold, self.left, self.right, self.value = [], [], [], [], []
        self._grow(X, y, depth=0)
        self.feature, self.threshold = np.array(self.feature), np.array(self.threshold)
        self.left, self.right, self.value = np.array(self.left), np.array(self.right), np.array(self.value)
        return self

    def _new_node(self, value):
        """Append an empty leaf that predicts value and return its index."""
        for lst, v in ((self.feature, -1), (self.threshold, 0.0), (self.left, -1), (self.right, -1),
                       (self.value, value)):
            lst.append(v)
        return len(self.value) - 1

    def _grow(self, X, y, depth):
        """Recursively split the rows at this node until a stopping rule makes it a leaf. Returns the node index."""
        node = self._new_node(y.mean())
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or np.all(y == y[0]):
            return node
        best = self._best_split(X, y)
        if best is None:                          # no split lowers the error: stay a leaf
            return node
        j, thr = best
        go_left = X[:, j] <= thr
        if go_left.all() or not go_left.any():    # safety: never make an empty child
            return node
        self.feature[node], self.threshold[node] = j, thr
        self.left[node] = self._grow(X[go_left], y[go_left], depth + 1)
        self.right[node] = self._grow(X[~go_left], y[~go_left], depth + 1)
        return node

    def _best_split(self, X, y):
        """Return (feature, threshold) with the lowest child SSE, or None.

        For one feature, sort the rows; then every split point k puts rows [:k] left and [k:] right.
        SSE(child) = sum(y^2) - (sum y)^2 / n, so running sums give the SSE of all splits in O(n)."""
        n, d = X.shape
        m = d if self.max_features is None else self.max_features
        feats = self.rng.choice(d, m, replace=False) if m < d else np.arange(d)
        parent_sse = ((y - y.mean()) ** 2).sum()
        best_gain, best = 1e-12, None
        L = self.min_samples_leaf
        for j in feats:
            order = np.argsort(X[:, j], kind="mergesort")
            xs, ys = X[order, j], y[order]
            cs, cs2 = np.cumsum(ys), np.cumsum(ys ** 2)
            k = np.arange(L, n - L + 1)            # left child gets the first k rows
            if len(k) == 0:
                continue
            k = k[xs[k - 1] < xs[np.minimum(k, n - 1)]]   # only split between two different values
            if len(k) == 0:
                continue
            sl, sl2 = cs[k - 1], cs2[k - 1]
            sr, sr2 = cs[-1] - sl, cs2[-1] - sl2
            sse = (sl2 - sl ** 2 / k) + (sr2 - sr ** 2 / (n - k))
            i = np.argmin(sse)
            gain = parent_sse - sse[i]
            if gain > best_gain:
                best_gain = gain
                lo, hi = xs[k[i] - 1], xs[k[i]]
                thr = 0.5 * (lo + hi)                 # threshold halfway between neighbors ...
                best = (j, thr if thr < hi else lo)   # ... unless rounding pushed it onto the upper value
        return best

    # ------------------------------------------------------------------------------------------ predicting
    def predict(self, X):
        """Send every row down the tree and return its leaf value."""
        X = np.asarray(X, float)
        node = np.zeros(len(X), int)
        while True:                                # walk all rows down the tree together
            inner = self.feature[node] >= 0
            if not inner.any():
                return self.value[node]
            f, t = self.feature[node[inner]], self.threshold[node[inner]]
            go_left = X[np.where(inner)[0], f] <= t
            node[inner] = np.where(go_left, self.left[node[inner]], self.right[node[inner]])


class RandomForest:
    """Bagged regression trees with random features per split, plus out-of-bag predictions."""
    def __init__(self, n_estimators=100, max_features=1.0, max_depth=None, min_samples_leaf=1,
                 bootstrap=True, random_state=None):
        self.n_estimators, self.max_features, self.max_depth = n_estimators, max_features, max_depth
        self.min_samples_leaf, self.bootstrap, self.random_state = min_samples_leaf, bootstrap, random_state

    def fit(self, X, y):
        """Train n_estimators trees, each on a bootstrap sample, and compute the out-of-bag prediction."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        m = max(1, int(round(self.max_features * d))) if isinstance(self.max_features, float) else self.max_features
        self.trees_, self.in_bag_ = [], []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n, n) if self.bootstrap else np.arange(n)   # bootstrap: n draws with replacement
            tree = RegressionTree(self.max_depth, self.min_samples_leaf, m, rng).fit(X[rows], y[rows])
            self.trees_.append(tree)
            self.in_bag_.append(np.bincount(rows, minlength=n) > 0)
        # Out-of-bag prediction: for each row, average only the trees that never saw it.
        votes, count = np.zeros(n), np.zeros(n)
        for tree, seen in zip(self.trees_, self.in_bag_):
            votes[~seen] += tree.predict(X[~seen])
            count[~seen] += 1
        self.oob_prediction_ = np.where(count > 0, votes / np.maximum(count, 1), np.nan)
        return self

    def predict(self, X, n_trees=None):
        """Average of the first n_trees trees (all by default)."""
        trees = self.trees_[:n_trees] if n_trees else self.trees_
        return np.mean([t.predict(X) for t in trees], axis=0)
