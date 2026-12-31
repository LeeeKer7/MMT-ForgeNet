"""Video scoring and tie-aware ROC area using average ranks."""

from itertools import groupby
from math import exp, fsum, isfinite


def probability(values):
    if len(values) != 4 or not all(isfinite(x) for x in values):
        raise ValueError("Four finite logit differences required")
    margin = fsum(v / 4 for v in values)
    odds = exp(-abs(margin))
    return (1 if margin >= 0 else odds) / (1 + odds)


def roc_area(truth, predictions):
    if set(truth) != set(predictions) or set(truth.values()) != {0, 1}:
        raise ValueError("Expected both classes and exactly one score per ID")
    if not all(isfinite(v) for v in predictions.values()):
        raise ValueError("Non-finite score")
    negatives = positives = credit = 0
    order = sorted(truth, key=predictions.get)
    for _, block in groupby(order, key=predictions.get):
        labels = [truth[k] for k in block]
        pos = sum(labels)
        neg = len(labels) - pos
        credit += pos * (2 * negatives + neg)
        positives += pos
        negatives += neg
    return credit / (2 * positives * negatives)
