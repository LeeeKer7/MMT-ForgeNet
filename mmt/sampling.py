"""Generate balanced source pairs for the six continuation epochs."""

from random import Random
from .splits import METHODS, partitions


def epoch_pairs(epoch):
    if epoch not in range(1, 7):
        raise ValueError("Choose a continuation epoch from 1 to 6")
    records = partitions()["train"]
    by_source = {}
    for key in records:
        method, identity = key.split("/")
        by_source.setdefault(identity[:3], {})[method] = key
    result = []
    cycle, odd = divmod(epoch + 9, 2)
    for position, group in enumerate(by_source.values()):
        first = position + cycle + 2 * odd
        for offset in (first, first + 1):
            result.append((group["original"], group[METHODS[offset % 4]]))
    Random(4210 + epoch).shuffle(result)
    return result
