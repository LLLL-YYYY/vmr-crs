"""Checks reported means against SEHFS Tables II–V, with no matched-fold inference."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, rankdata


ROOT = Path(__file__).resolve().parents[1]
results = ROOT / "results"
local = json.loads((results / "vmrcrs_v1.json").read_text())
with (results / "published_sehfs_tables.csv").open() as file:
    published = {(r["dataset"], r["metric"], r["method"]): float(r["mean"])
                 for r in csv.DictReader(file)}
methods = ["VMR-CRS", "SEHFS", "DHLI", "GRAFS", "MSFS", "MIFS", "SPLDG", "SRFS", "MSSL"]
assert len(published) == 256
audit = {}
for metric in ["AP", "Cov", "HL", "RL"]:
    sign = -1 if metric == "AP" else 1
    rows, values_by_dataset = [], []
    for row in local:
        dataset = row["dataset"]
        baseline = [published[dataset, metric, method] for method in methods[1:]]
        assert baseline[0] == row["sehfs"][metric]
        value = row["summary"][metric]["mean"]
        # Half of the last published unit is the maximum rounding error.
        gain = sign * (baseline[0] - value)
        values_by_dataset.append([value, *baseline])
        rows.append({"dataset": dataset, "local_mean": value, "published_mean": baseline[0],
                     "favorable_nominal": bool(gain > 0),
                     "direction_robust_to_rounding": bool(abs(gain) > 0.0005),
                     "rank": rankdata(sign * np.array([value, *baseline])).tolist()})
    test = friedmanchisquare(*np.array(values_by_dataset).T)
    audit[metric] = {
        "friedman_tie_corrected": float(test.statistic),
        "rows": rows,
        "eight_dataset_average_rank": dict(zip(methods, np.mean([r["rank"] for r in rows], axis=0))),
        "six_dataset_average_rank": dict(zip(methods, np.mean([
            r["rank"] for r in rows if r["dataset"] not in ("YEAST", "IAPRTC12")
        ], axis=0))),
    }
(results / "published_comparison_audit.json").write_text(json.dumps(audit, indent=2))
for metric, result in audit.items():
    print(metric, result["eight_dataset_average_rank"], result["friedman_tie_corrected"])
print("Nominal favorable cells", sum(r["favorable_nominal"] for m in audit.values() for r in m["rows"]))
print("Reference values, including baseline ordering, verified against published table extraction")
