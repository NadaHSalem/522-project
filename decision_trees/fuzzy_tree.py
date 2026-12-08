"""
Binary fuzzy decision tree on one-dimensional matching scores, after
Hanmandlu et al. (2016), Section 4.2 (and Kumar et al. 2013).

Two classes: 0 = "genuine" (patch matches clean fabric) and 1 = "imposter"
(defective). Each training score gets a fuzzy membership in its own class
(Gaussian, eq. 14, or trapezoidal, eq. 15). Splits are chosen with a fuzzy Gini
index or fuzzy entropy computed from membership MASS instead of sample counts
(eq. 16-17); growth stops with the thresholds theta_c / theta_l.

Where the paper is vague, this implementation chooses:
  * the split with the LOWEST fuzzy impurity is taken (the paper says "maximum
    fuzzy Gini", which reads as a typo for impurity);
  * stopping: the paper (eq. 18-19) makes a node a leaf only if BOTH its dominant
    class holds >= theta_c of the mass AND it holds <= theta_l percent of the total
    mass (stop="both", the default); stop="either" stops on either test;
  * class masses are balanced so the rare defective class is not swamped;
  * inference sends a score to one leaf and returns that leaf's defect share
    of membership mass (a soft score in [0, 1]); defective if > 0.5.
"""
import numpy as np


def memberships(scores, y, kind="gaussian"):
    """Membership of every score in its own class (different-function mode)."""
    eta = np.zeros(len(scores))
    for c in (0, 1):
        s = scores[y == c]
        if len(s) == 0:
            continue
        mu, sigma = s.mean(), max(s.std(), 1e-9)
        x = scores[y == c]
        if kind == "gaussian":                                   # eq. (14)
            eta[y == c] = np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
        elif kind == "trapezoid":                                # eq. (15)
            a, b = s.min(), s.max()
            beta, gamma = max(mu - sigma, a + 1e-9), min(mu + sigma, b - 1e-9)
            up = (x - a) / (beta - a)
            down = (b - x) / (b - gamma)
            eta[y == c] = np.clip(np.minimum(np.minimum(up, 1.0), down), 0.0, 1.0)
        else:
            raise ValueError(kind)
    return eta


def _impurity(m0, m1, criterion):
    """Impurity of a node (or array of nodes) with class masses m0, m1."""
    s = m0 + m1
    with np.errstate(divide="ignore", invalid="ignore"):
        p0, p1 = np.where(s > 0, m0 / s, 0.0), np.where(s > 0, m1 / s, 0.0)
        if criterion == "gini":
            return 1.0 - p0 ** 2 - p1 ** 2
        h = lambda p: np.where(p > 0, -p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
        return h(p0) + h(p1)


class FuzzyTree:
    def __init__(self, membership="gaussian", criterion="gini", theta_c=0.95,
                 theta_l=1.0, max_depth=12, stop="both"):
        self.membership, self.criterion, self.stop = membership, criterion, stop
        self.theta_c, self.theta_l, self.max_depth = theta_c, theta_l, max_depth

    def fit(self, X, y):
        s = np.asarray(X, dtype=float).ravel()
        y = np.asarray(y).astype(int)
        eta = memberships(s, y, self.membership)
        # balance the two classes by membership mass
        w = eta.copy()
        total = eta.sum()
        for c in (0, 1):
            mass = eta[y == c].sum()
            if mass > 0:
                w[y == c] *= total / (2 * mass)
        order = np.argsort(s, kind="stable")
        self._total = w.sum()
        self.root = self._grow(s[order], w[order], y[order], 0)
        return self

    def _grow(self, s, w, y, depth):
        m0, m1 = w[y == 0].sum(), w[y == 1].sum()
        S = m0 + m1
        leaf = dict(p=(m1 / S) if S > 0 else 0.0)
        pure = S > 0 and max(m0, m1) / S >= self.theta_c
        small = S <= 0 or 100 * S / self._total <= self.theta_l
        stop_now = (pure and small) if self.stop == "both" else (pure or small)
        if stop_now or depth >= self.max_depth or len(s) < 2:
            return leaf
        c0, c1 = np.cumsum(w * (y == 0)), np.cumsum(w * (y == 1))
        valid = s[:-1] < s[1:]                       # split between distinct scores
        if not valid.any():
            return leaf
        l0, l1 = c0[:-1], c1[:-1]
        r0, r1 = m0 - l0, m1 - l1
        L, R = l0 + l1, r0 + r1
        imp = (L / S) * _impurity(l0, l1, self.criterion) \
            + (R / S) * _impurity(r0, r1, self.criterion)
        imp = np.where(valid, imp, np.inf)
        i = int(np.argmin(imp))
        if imp[i] >= _impurity(m0, m1, self.criterion) - 1e-12:
            return leaf                               # no split reduces impurity
        thr = (s[i] + s[i + 1]) / 2
        return dict(thr=thr,
                    left=self._grow(s[:i + 1], w[:i + 1], y[:i + 1], depth + 1),
                    right=self._grow(s[i + 1:], w[i + 1:], y[i + 1:], depth + 1))

    def _route(self, x):
        node = self.root
        while "thr" in node:
            node = node["left"] if x <= node["thr"] else node["right"]
        return node["p"]

    def predict_proba(self, X):
        p = np.array([self._route(x) for x in np.asarray(X, dtype=float).ravel()])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    def get_n_leaves(self):
        def count(n):
            return 1 if "thr" not in n else count(n["left"]) + count(n["right"])
        return count(self.root)

    def get_depth(self):
        def depth(n):
            return 0 if "thr" not in n else 1 + max(depth(n["left"]), depth(n["right"]))
        return depth(self.root)
