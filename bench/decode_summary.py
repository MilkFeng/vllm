# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare four-rank decode bursts and optionally export the local-only window."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def reduce_runs(folder):
    samples = defaultdict(list)
    with ExitStack() as files:
        sources = [
            csv.DictReader(files.enter_context((folder / f"rank{i}.csv").open()))
            for i in range(4)
        ]
        for rows in zip(*sources, strict=True):
            row = rows[0]
            for i, other in enumerate(rows):
                assert int(other["rank"]) == i
                for key in (
                    "shape",
                    "source",
                    "n",
                    "k",
                    "h",
                    "repeat",
                    "burst",
                    "selected",
                ):
                    assert row[key] == other[key], (folder, key, row, other)
            latency = [
                max(float(r[field]) for r in rows) for field in ("native", "candidate")
            ]
            sample = (*latency, int(row["selected"]), int(row["burst"]))
            for n in (row["n"], "all"):
                samples[row["shape"], n, row["h"]].append(sample)
    for (shape, n, h), values in samples.items():
        base, active, hits, total = np.asarray(values).T
        result = dict(
            run=folder.name,
            shape=shape,
            n=n,
            h=int(h),
            samples=len(values),
            wins=int(sum(active < base)),
            selected=int(hits.sum()),
            calls=int(total.sum()),
            gain_pct=100 * (1 - np.median(active) / np.median(base)),
        )
        for q in (50, 95, 99):
            result[f"baseline_p{q}_us"] = np.percentile(base, q)
            result[f"p{q}_us"] = np.percentile(active, q)
        yield result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibrate", type=Path)
    args = parser.parse_args()
    rows = [row for folder in args.runs for row in reduce_runs(folder)]
    with args.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["n"] == "all":
            print(
                r["run"],
                r["shape"],
                *(
                    round(r[k], 2)
                    for k in (
                        "baseline_p50_us",
                        "p50_us",
                        "baseline_p95_us",
                        "p95_us",
                        "gain_pct",
                    )
                ),
                f"{r['wins']}/{r['samples']}",
            )
    if args.calibrate:
        assert len(args.runs) == 1
        cohort = [r for r in rows if r["shape"] == "local"]
        row = next(r for r in cohort if r["n"] == "all")
        assert row["selected"] == row["calls"]
        costs = {k: float(v) for k, v in row.items() if k.endswith("_us")}
        record = dict(
            hidden=row["h"],
            max_source=max(int(r["n"]) for r in cohort if r["n"] != "all"),
            max_sources=1,
            max_active=1,
            switch_us=25.0,
            experts=256 if row["h"] == 2048 else 64,
            expert_kernel="TritonExperts",
            require_native=True,
            **costs,
        )
        args.calibrate.write_text(
            json.dumps({"paths": {"active_rank_sparse": record}}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
