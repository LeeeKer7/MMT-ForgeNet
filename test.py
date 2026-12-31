"""Command-line evaluation of a compatible clip classifier or exported logits."""

import argparse
import csv
from pathlib import Path
from mmt.metrics import probability, roc_area
from mmt.splits import partitions

FIELDS = ["video", "label", *[f"margin{i}" for i in range(4)], "p_fake"]


def read_scores(path, truth):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["video"]
            if key in scores or truth.get(key) != int(row["label"]):
                raise ValueError(f"Duplicate, unknown or mislabeled ID {key}")
            scores[key] = probability([float(row[col]) for col in FIELDS[2:6]])
    return scores


def infer(model, folder, truth, output, device):
    import torch
    from mmt.frames import ClipReader

    reader = ClipReader()
    model = model.to(device).eval()
    with torch.inference_mode(), output.open(
        "x", newline="", encoding="utf8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for key, y in truth.items():
            logits = model(reader.read(folder / key).to(device))
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            if (
                not isinstance(logits, torch.Tensor)
                or logits.shape != (4, 2)
                or not logits.is_floating_point()
            ):
                raise ValueError("Expected two floating point logits for each clip")
            margins = logits.float().diff(dim=1).flatten().tolist()
            writer.writerow([key, y, *margins, probability(margins)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scores", type=Path)
    mode.add_argument("--model", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    sets = partitions()
    if not args.model and (args.root or args.out):
        parser.error("--root and --out require --model")
    if not (args.model or args.scores):
        for part, records in sets.items():
            print(part, len(records), "videos", sum(records.values()), "manipulated")
        return
    truth = sets[args.split]
    if args.model:
        if not (args.root and args.out):
            parser.error("Provide --root and --out for inference")
        import torch

        net = torch.jit.load(str(args.model), map_location=args.device)
        infer(net, args.root, truth, args.out, args.device)
    values = read_scores(args.scores or args.out, truth)
    print(f"{args.split} video ROC-AUC {100*roc_area(truth,values):.3f}%")


if __name__ == "__main__":
    main()
