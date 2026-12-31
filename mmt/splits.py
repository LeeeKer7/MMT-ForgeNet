"""Check the paired-source design of the four-method experiment."""

import csv
import re
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def partitions():
    owner = {}
    result = {}
    for name, size in (("train", 720), ("val", 140), ("test", 140)):
        with (HOME / "splits" / f"{name}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            records = list(csv.DictReader(stream))
        labels = {r["video"]: int(r["label"]) for r in records}
        if len(records) != len(labels) or len(labels) != size * 5:
            raise ValueError(f"{name} has duplicate or missing records")
        sources = {k[9:] for k in labels if re.fullmatch(r"original/[0-9]{3}", k)}
        if len(sources) != size or sources.intersection(owner):
            raise ValueError(f"Invalid or shared sources in {name}")
        owner.update(dict.fromkeys(sources, name))
        pairs = {}
        for key in labels:
            if re.fullmatch(r"Deepfakes/[0-9]{3}_[0-9]{3}", key):
                a, b = key.split("/")[1].split("_")
                pairs[a] = b
        expected = {f"original/{a}": 0 for a in sources}
        for a in sources:
            b = pairs.get(a)
            if b not in sources or b == a or pairs[b] != a:
                raise ValueError(f"Invalid pair for {a}")
            expected.update({f"{method}/{a}_{b}": 1 for method in METHODS})
        if labels != expected:
            raise ValueError(f"Unexpected manipulation or label in {name}")
        result[name] = labels
    return result
