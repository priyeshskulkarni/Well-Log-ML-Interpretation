"""Pure-Python Gaussian Naive Bayes lithofacies classifier with log-resistivity transform."""
from __future__ import annotations

import math
from collections import defaultdict
from .petrophysics import LogSample


def _vec(s: LogSample) -> list[float]:
    return [s.gr_api, s.rhob_gcc, s.nphi_v, math.log(max(0.1, s.rt_ohmm)), s.dt_usft]


class GaussianFaciesClassifier:
    def __init__(self) -> None:
        self.priors: dict[str, float] = {}
        self.stats: dict[str, list[tuple[float, float]]] = {}

    def fit(self, dataset: list[tuple[LogSample, str]]) -> "GaussianFaciesClassifier":
        grouped: dict[str, list[list[float]]] = defaultdict(list)
        for sample, label in dataset:
            grouped[label].append(_vec(sample))
        total = len(dataset)
        for label, vecs in grouped.items():
            self.priors[label] = math.log(len(vecs) / total)
            dim = len(vecs[0])
            col_stats: list[tuple[float, float]] = []
            for d in range(dim):
                vals = [v[d] for v in vecs]
                mu = sum(vals) / len(vals)
                var = sum((x - mu) ** 2 for x in vals) / max(1, len(vals) - 1)
                col_stats.append((mu, max(var, 1e-4)))
            self.stats[label] = col_stats
        return self

    def predict(self, sample: LogSample) -> str:
        x = _vec(sample)
        best_label = ""
        best_score = -1e18
        for label, prior in self.priors.items():
            score = prior
            for xi, (mu, var) in zip(x, self.stats[label]):
                score += -0.5 * math.log(2.0 * math.pi * var) - ((xi - mu) ** 2) / (2.0 * var)
            if score > best_score:
                best_score = score
                best_label = label
        return best_label


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true))
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return round(sum(f1s) / max(1, len(f1s)), 4)
