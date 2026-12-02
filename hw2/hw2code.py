from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


def _split_scores(feature_vector, binary_target, min_samples_leaf):
    """Вычисляет отрицательный взвешенный Джини для допустимых порогов."""
    order = np.argsort(feature_vector, kind="stable")
    values = feature_vector[order]
    positions = np.flatnonzero(values[:-1] < values[1:]) + 1
    right_count = len(values) - positions
    allowed = (positions >= min_samples_leaf) & (right_count >= min_samples_leaf)
    positions, right_count = positions[allowed], right_count[allowed]
    if positions.size == 0:
        return np.empty(0), np.empty(0)

    positive = np.cumsum(binary_target[order], dtype=np.int64)
    left_positive = positive[positions - 1]
    right_positive = positive[-1] - left_positive
    left_impurity = left_positive * (positions - left_positive) / positions
    right_impurity = right_positive * (right_count - right_positive) / right_count
    scores = -2 * (left_impurity + right_impurity) / len(values)

    lower, upper = values[positions - 1], values[positions]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds <= lower, upper, thresholds)
    return thresholds, scores


def _best_index(scores):
    return np.flatnonzero(scores >= scores.max() - 4 * np.finfo(float).eps)[0]


def find_best_split(feature_vector, target_vector):
    """Возвращает пороги, оценки Джини, лучший порог и его оценку.

    При равных оценках выбирается меньший порог. Если разбиений нет,
    массивы пусты, а лучший порог и оценка равны None.
    """
    feature = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    if feature.ndim != 1 or target.ndim != 1 or feature.shape != target.shape:
        raise ValueError("Expected two one-dimensional arrays of equal length")
    if not np.isfinite(feature).all():
        raise ValueError("Numeric features must be finite")
    classes = np.unique(target)
    if len(classes) > 2:
        raise ValueError("Only binary classification is supported")
    binary_target = target == classes[-1] if classes.size else target
    thresholds, scores = _split_scores(feature, binary_target, 1)
    if not thresholds.size:
        return thresholds, scores, None, None
    best = _best_index(scores)
    return thresholds, scores, thresholds[best], scores[best]


def _sample_limit(name, value, default, n_samples):
    if value is None:
        return default
    if isinstance(value, Integral) and not isinstance(value, bool) and value >= default:
        return int(value)
    if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
        return max(default, ceil(value * n_samples))
    raise ValueError(f"Invalid {name}: {value!r}")


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Жадное бинарное дерево с критерием Джини и разбиениями по категориям."""

    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _prepare_features(self, X):
        if not self._real_features:
            return X
        numeric = X[:, self._real_features].astype(float)
        if not np.isfinite(numeric).all():
            raise ValueError("Numeric features must be finite")
        if len(self._real_features) == X.shape[1]:
            return numeric
        X = X.astype(object, copy=True)
        X[:, self._real_features] = numeric
        return X

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=None)
        if len(self.feature_types) != X.shape[1] or any(
            kind not in {"real", "categorical"} for kind in self.feature_types
        ):
            raise ValueError("Specify one valid feature type per column")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral)
            or isinstance(self.max_depth, bool)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        classes, encoded_y = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("Only binary classification is supported")

        self._real_features = [
            index for index, kind in enumerate(self.feature_types) if kind == "real"
        ]
        X = self._prepare_features(X)
        self._min_samples_leaf = _sample_limit(
            "min_samples_leaf", self.min_samples_leaf, 1, len(y)
        )
        self._min_samples_split = max(
            2 * self._min_samples_leaf,
            _sample_limit("min_samples_split", self.min_samples_split, 2, len(y)),
        )
        self.depth_ = 0
        self.n_leaves_ = 0
        self._tree = self._fit_node(X, encoded_y, depth=0)
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        return self

    def _fit_node(self, X, y, depth):
        positives = y.sum()
        majority = int(positives > len(y) - positives)
        if (
            positives == 0 or positives == len(y)
            or len(y) < self._min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return self._leaf(majority, depth)

        best_score, node, left_mask = -np.inf, None, None
        for feature, kind in enumerate(self.feature_types):
            values = X[:, feature]
            if kind == "categorical":
                categories, inverse, counts = np.unique(
                    values, return_inverse=True, return_counts=True
                )
                rates = np.bincount(inverse, weights=y) / counts
                order = np.argsort(rates, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                values = ranks[inverse]
            else:
                values = values.astype(float, copy=False)

            thresholds, scores = _split_scores(values, y, self._min_samples_leaf)
            if scores.size == 0:
                continue
            best = _best_index(scores)
            if scores[best] <= best_score + 4 * np.finfo(float).eps:
                continue

            best_score = scores[best]
            threshold = thresholds[best]
            left_mask = values < threshold
            node = {"type": "nonterminal", "feature_split": feature}
            if kind == "categorical":
                node["categories_split"] = frozenset(categories[ranks < threshold])
            else:
                node["threshold"] = threshold

        if node is None:
            return self._leaf(majority, depth)

        right_mask = ~left_mask
        node["left_child"] = self._fit_node(X[left_mask], y[left_mask], depth + 1)
        node["right_child"] = self._fit_node(X[right_mask], y[right_mask], depth + 1)
        return node

    def _leaf(self, majority, depth):
        self.depth_ = max(self.depth_, depth)
        self.n_leaves_ += 1
        return {"type": "terminal", "class": majority}

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                goes_left = value < node["threshold"]
            else:
                goes_left = value in node["categories_split"]
            node = node["left_child"] if goes_left else node["right_child"]
        return node["class"]

    def predict(self, X):
        check_is_fitted(self, attributes=["classes_"])
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of features")
        X = self._prepare_features(X)
        encoded = np.fromiter(
            (self._predict_node(row, self._tree) for row in X), dtype=int, count=len(X)
        )
        return self.classes_[encoded]
