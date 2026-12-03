"""Run a common diagnostic panel and summarize mechanism evidence."""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import OUT, execute, evaluation_jobs


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def summarize(rows):
    keys = (
        "burned_cells", "cov_mean", "uav_cov_mean", "depleted", "explored",
        "aoi_mean", "longest_disconnect", "uncontained_exposure",
        "base_only_coverage_steps", "sync_events", "relay_redundant_windows",
        "explore_low_value_locked_windows",
    )
    result = {}
    for n in sorted({row["n"] for row in rows}):
        part = [row for row in rows if row["n"] == n]
        result[n] = {key: float(np.mean([row[key] for row in part])) for key in keys}
        components = sorted({key for row in part for key in row["reward_components"]})
        result[n]["reward_components"] = {
            key: float(np.mean([row["reward_components"].get(key, 0.0) for row in part]))
            for key in components
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-bc", required=True)
    parser.add_argument("--latest", required=True)
    parser.add_argument("--start", type=int, default=1100000)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    policies = {
        "h3": None,
        "explore": None,
        "relay": None,
        "old_bc": args.old_bc,
        "latest": args.latest,
    }
    report = {}
    for name, checkpoint in policies.items():
        kind = "mappo" if checkpoint else name
        tag = f"mechanism_{name}"
        rows = execute(
            evaluation_jobs(kind, [3, 4, 5, 6], args.count, args.start, tag,
                            checkpoint, threshold=300, relay_mode="one"),
            OUT / f"{tag}.jsonl", args.workers,
        )
        report[name] = summarize(rows)
    h3_rows = load(OUT / "mechanism_h3.jsonl")
    report["h3_training_reference"] = {
        str(n): {
            "burn_scale": float(np.mean([r["burned_cells"] for r in h3_rows if r["n"] == n])),
            "coverage": float(np.mean([r["cov_mean"] for r in h3_rows if r["n"] == n])),
            "depletion": float(np.mean([r["depleted"] for r in h3_rows if r["n"] == n])),
        } for n in (3, 4, 5, 6)
    }
    (OUT / "mechanism_diagnostics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
