# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate and validate separate prefill and decode windows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from summarize import BASE, POLICIES, ranks, save

A, B = POLICIES[1:3]


def automatic(folder):
    groups = defaultdict(list)
    for batch in ranks(folder, "csv"):
        r = batch[0]
        assert all(int(x["bad"]) == 0 for x in batch)
        if r["repeat"] == "0":
            continue
        us = max(float(x["us"]) for x in batch)
        if r["requested"] == BASE:
            reference = us
        else:
            groups[r["slots"], r["backend"], r["reason"]].append((reference, us))
    for (slots, policy, reason), pairs in groups.items():
        base, times = map(np.array, zip(*pairs))
        yield dict(
            slots=slots,
            backend=policy,
            reason=reason,
            samples=len(base),
            baseline_p50_us=np.median(base),
            p50_us=np.median(times),
            baseline_p95_us=np.percentile(base, 95),
            p95_us=np.percentile(times, 95),
        )


def scenarios(folder):
    groups = defaultdict(list)
    reference = {}
    for batch in ranks(folder, "csv"):
        r = batch[0]
        if r["repeat"] == "0":
            continue
        assert all(int(x["bad"]) == 0 for x in batch)
        us = max(float(x["us"]) for x in batch)
        key = (r["case"], r["repeat"], r["slots"])
        mode = r["requested"]
        if mode == BASE:
            reference[key] = us
            continue
        sizes = json.loads(r["sizes"])
        n = sizes[0]
        if mode == A and n >= 128:
            frac = int(r["dispatch_rows"]) / (3 * sum(sizes))
            segment = "low" if frac <= 0.4 else "high"
            shape = r["source"]
        elif mode == B and n <= 16:
            segment = "active" + r["active"]
            shape = "small"
            n = "1-16"
        else:
            continue
        switch = max(float(x.get("switch_us", 0)) for x in batch)
        groups[mode, n, shape, segment, r["slots"]].append(
            (reference[key], us, switch, r["backend"] == mode)
        )
    for (mode, n, shape, segment, slots), cases in groups.items():
        base, times, switch, used = map(np.array, zip(*cases))
        yield dict(
            run=folder.name,
            mode=mode,
            n=n,
            shape=shape,
            segment=segment,
            slots=slots,
            samples=len(base),
            used=int(sum(used)),
            wins=int(sum(times < base)),
            speedup=np.median(base) / np.median(times),
            p50_us=np.median(times),
            p95_us=np.percentile(times, 95),
            baseline_p50_us=np.median(base),
            baseline_p95_us=np.percentile(base, 95),
            switch_us=np.percentile(switch[switch > 0], 95) if any(switch) else 0.0,
        )


def straggler(folder):
    groups = defaultdict(list)
    for batch in ranks(folder, "csv"):
        if int(batch[0]["case"]) < 6:
            continue
        assert all(int(r["bad"]) == 0 for r in batch)
        for row in batch[:2]:
            first = float(row["first_us"])
            both = 2 * float(row["us"])
            groups[row["backend"], row["rank"]].append((first, both - first, both))
    for (mode, rank), values in groups.items():
        medians = np.median(values, axis=0)
        yield dict(
            run=folder.name,
            mode=mode,
            rank=rank,
            n=len(values),
            first_us=medians[0],
            second_us=medians[1],
            pair_us=medians[2],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    args = parser.parse_args()
    out = args.root / "summary"
    out.mkdir(exist_ok=True)
    delays = [
        row
        for folder in sorted(args.root.glob("straggler-*"))
        if folder.is_dir()
        for row in straggler(folder)
    ]
    if delays:
        save(out / "straggler.csv", delays)
    records = [
        r
        for run in ("fused-matrix", "target-matrix")
        for r in scenarios(args.root / run)
    ]
    save(out / "scenarios.csv", records)
    if (args.root / "auto-matrix").exists():
        save(out / "auto.csv", list(automatic(args.root / "auto-matrix")))
    # Use the first seed only. Later measurements never enter the decision.
    cfg = dict(max_remote_ratio=0.4, min_bytes=0, paths={})
    for row in records:
        if row["run"] != "fused-matrix" or row["slots"] != "2":
            continue
        mode = row["mode"]
        if (
            mode == A
            and row["shape"] == "equal"
            and row["n"] == 512
            and row["segment"] == "low"
        ):
            bounds = dict(min_source=512, max_source=512)
        elif mode == B and row["segment"] == "active1":
            bounds = dict(max_source=16, max_active=1)
        else:
            continue
        costs = {k: float(v) for k, v in row.items() if k.endswith("_us")}
        if not costs["switch_us"]:
            # No event time in the original capture. Use a conservative budget.
            costs["switch_us"] = 25.0
        cfg["paths"][mode] = dict(hidden=4096, **bounds, **costs)
    (out / "scenarios.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
