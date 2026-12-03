"""Measure how translating an 8 x 8 handwritten digit affects 1-NN accuracy."""
import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

DATA_URL = ("https://archive.ics.uci.edu/static/public/80/"
            "optical+recognition+of+handwritten+digits.zip")
DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def load_split(archive, name):
    with archive.open("optdigits." + name) as stream:
        rows = np.loadtxt(stream, delimiter=",", dtype=np.float32)
    return rows[:, :-1].reshape(-1, 8, 8), rows[:, -1].astype(int)


def shift(images, dy, dx):
    """Move ink within the frame, filling exposed cells with zero."""
    padded = np.pad(images, ((0, 0), (2, 2), (2, 2)))
    return padded[:, 2-dy:10-dy, 2-dx:10-dx]


def nearest(images, references, labels):
    # All coordinates and squared distances are small, exactly represented integers.
    bank = np.ascontiguousarray(references.reshape(-1, 64))
    squared_norms = (bank * bank).sum(axis=1)
    predictions = []
    for start in range(0, len(images), 64):
        batch = images[start:start+64].reshape(-1, 64)
        # The query norm is constant across reference candidates, so omit it.
        scores = squared_norms - 2 * (batch @ bank.T)
        predictions.extend(labels[np.argmin(scores, axis=1)])
    return np.asarray(predictions)


def run(train, train_y, test, test_y):
    versions = [train] + [shift(train, *offset) for offset in DIRECTIONS.values()]
    banks = {"original": (train, train_y),
             "augmented": (np.concatenate(versions), np.tile(train_y, len(versions)))}
    conditions = {"original": test}
    for distance in (1, 2):
        for name, (dy, dx) in DIRECTIONS.items():
            conditions[f"{name}{distance}"] = shift(test, dy*distance, dx*distance)

    results = {}
    for name, images in conditions.items():
        results[name] = {}
        for method, (references, labels) in banks.items():
            pred = nearest(images, references, labels)
            results[name][method] = {
                "correct": int((pred == test_y).sum()), "total": len(test_y),
                "predictions": pred.tolist()}
    return {"train_size": len(train_y), "test_labels": test_y.tolist(), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local UCI ZIP (optional)")
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.archive:
        source = args.archive
    else:
        with urlopen(DATA_URL, timeout=60) as response:
            source = io.BytesIO(response.read())
    with ZipFile(source) as archive:
        results = run(*load_split(archive, "tra"), *load_split(archive, "tes"))
    args.out.write_text(json.dumps(results, separators=(",", ":")) + "\n")
    for condition, methods in results["results"].items():
        print(condition, {key: f"{v['correct']}/{v['total']}" for key, v in methods.items()})
