"""Run matched development folds with no original-split or baseline-parity claim."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.io import arff
from sklearn.metrics import coverage_error, label_ranking_average_precision_score
from sklearn.metrics import label_ranking_loss
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from selectors_mvml import neighbors, projection_select, relief_select


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("AP", "Cov", "HL", "RL")
METHODS = ("vmr_reconstruction", "flat_relief", "relief_no_gate",
           "marginal", "single_projection", "paired_projection")


def load_dataset(path, spec):
    dimensions, labels = spec["dimensions"], spec["labels"]
    width = sum(dimensions)
    if path.suffix.lower() == ".arff":
        table, meta = arff.loadarff(path)
        columns = meta.names()
        if len(columns) != width + labels:
            raise ValueError(f"{path}: unexpected number of ARFF columns")
        if spec.get("arff_labels_first"):
            names, features = columns[:labels], columns[labels:]
        else:
            features, names = columns[:width], columns[width:]
        order = spec.get("arff_view_order", list(range(len(dimensions))))
        native_widths = [dimensions[i] for i in order]
        native_views = np.split(np.asarray(features), np.cumsum(native_widths)[:-1])
        features = np.concatenate([native_views[order.index(i)] for i in range(len(order))])
        x = np.column_stack([table[c].astype(float) for c in features])
        y = np.column_stack([table[c].astype(int) for c in names])
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            x, y = saved["X"], saved["Y"]
            names = saved["label_names"].tolist()
    else:
        raise ValueError("Use ARFF or a canonical NPZ with X, Y and label_names")
    if (x.ndim != 2 or x.shape[1] != width or y.shape != (len(x), labels)
            or len(names) != labels or len(set(names)) != labels
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError(f"{path}: unexpected dataset schema or invalid values")
    return x.astype(float), y.astype(int), names


def mlknn(train, targets, test, cfg):
    count = min(cfg["mlknn_neighbors"], len(train) - 1)
    smooth = cfg["mlknn_smoothing"]
    train_counts = targets[neighbors(train, train, count, True)].sum(axis=1)
    test_counts = targets[neighbors(test, train, count)].sum(axis=1)
    prior = (smooth + targets.sum(axis=0)) / (2 * smooth + len(train))
    scores = np.empty(test_counts.shape)
    for label in range(targets.shape[1]):
        positive = targets[:, label].astype(bool)
        c = train_counts[:, label]
        positive_hist = np.bincount(c[positive], minlength=count + 1)
        negative_hist = np.bincount(c[~positive], minlength=count + 1)
        at = test_counts[:, label]
        p = prior[label] * (smooth + positive_hist[at]) / (smooth * (count + 1) + positive.sum())
        n = (1 - prior[label]) * (smooth + negative_hist[at]) / (
            smooth * (count + 1) + (~positive).sum()
        )
        scores[:, label] = p / (p + n)
    return scores


def metrics(y, scores):
    # Ties handled by sklearn; coverage uses (rank - 1)/q for nonempty truth.
    valid = y.any(axis=1)
    coverage = (coverage_error(y[valid], scores[valid]) - 1) * valid.mean() if valid.any() else 0
    return dict(zip(METRICS, [
        label_ranking_average_precision_score(y, scores),
        coverage / y.shape[1],
        np.mean((scores >= 0.5) != y),
        label_ranking_loss(y, scores),
    ]))


def select(x, y, groups, budget, cfg, method):
    if method in METHODS[:3]:
        return relief_select(x, y, groups, budget, cfg, method), []
    if method == "marginal":
        relevance = np.sum((x.T @ (y - y.mean(axis=0)))**2, axis=1)
        return np.argsort(-relevance, kind="stable")[:budget], []
    return projection_select(x, y, groups, budget, cfg, method == "paired_projection")


def run(name, path, cfg, output):
    spec = cfg["datasets"][name]
    x, y, labels = load_dataset(path, spec)
    groups = np.repeat(np.arange(len(spec["dimensions"])), spec["dimensions"])
    budget = math.ceil(x.shape[1] * cfg["budget_fraction"])
    manifest = {
        "dataset": name, "filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "samples": len(y), "dimensions": spec["dimensions"], "labels": labels,
        "label_counts": y.sum(axis=0).tolist(), "empty_label_rows": int((~y.any(axis=1)).sum()),
        "duplicate_feature_rows": int(len(x) - len(np.unique(x, axis=0))),
    }
    (output / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=2))
    rows, details = [], []
    cv = KFold(n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"])
    for fold, (train, test) in enumerate(cv.split(x), start=1):
        scaler = StandardScaler().fit(x[train])
        x_train, x_test = scaler.transform(x[train]), scaler.transform(x[test])
        for method in METHODS:
            start = time.perf_counter()
            features, trace = select(x_train, y[train], groups, budget, cfg, method)
            assert len(np.unique(features)) == budget
            scores = mlknn(x_train[:, features], y[train], x_test[:, features], cfg)
            elapsed = time.perf_counter() - start
            values = metrics(y[test], scores)
            rows.append({"dataset": name, "fold": fold, "method": method, **values,
                         "pair_steps": sum(len(block) == 2 for block in trace),
                         "seconds": elapsed})
            details.append({"fold": fold, "method": method, "features": features.tolist(),
                            "test_rows": test.tolist()})
        print(f"{name} fold {fold}/{cfg['folds']} completed", flush=True)
    with (output / f"{name}_folds.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / f"{name}_selections.json").write_text(json.dumps(details))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("data", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/independent")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.name, args.data, json.loads(args.config.read_text()), args.output)


if __name__ == "__main__":
    main()
