# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce raw EP runs and audit rank agreement, latency and logical traffic."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

import numpy as np

BASE = "baseline"
POLICIES = (BASE, "token_sparse", "active_rank_sparse", "token_sparse_active_rank")
TIMES = (
    "analysis_us",
    "metadata_us",
    "host_wait_us",
    "decision_us",
    "planning_us",
    "dispatch_us",
    "expert_us",
    "combine_us",
    "switch_us",
)
PLAN = (
    "step_id",
    "layer_id",
    "sizes",
    "active_rank_mask",
    "active_edge_mask",
    "wire_count",
    "send_count",
    "recv_count",
    "backend",
    "token_policy",
    "fallback_reason",
    "fanout_histogram",
    "precision_contract",
    "switched",
)


def percentiles(values, name):
    return {
        f"{name}_p{q}": round(float(v), 4)
        for q, v in zip((50, 95, 99), np.percentile(values, [50, 95, 99]))
    }


def save(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranks(folder, suffix, incomplete=None):
    with ExitStack() as stack:
        files = [
            stack.enter_context((folder / f"rank{r}.{suffix}").open()) for r in range(4)
        ]
        read = csv.DictReader if suffix == "csv" else lambda f: map(json.loads, f)
        for group in zip_longest(*map(read, files)):
            if None in group:
                # Only an explicitly reported final all-padding round can be partial.
                assert incomplete is not None and not incomplete, folder
                present = [r for r in group if r is not None]
                for r in present:
                    assert not any(r["active_rank_mask"])
                    assert all(r[key] == present[0][key] for key in PLAN)
                    incomplete.append((r["step_id"], r["layer_id"], r["rank"]))
                continue
            first = group[0]
            fields = (
                PLAN
                if suffix == "jsonl"
                else (
                    "case",
                    "repeat",
                    "sizes",
                    "route",
                    "topk",
                    "slots",
                    "requested",
                    "backend",
                    "active",
                    "reason",
                    "dispatch_rows",
                    "combine_rows",
                )
            )
            for rank, row in enumerate(group):
                assert int(row["rank"]) == rank
                for key in fields:
                    assert row[key] == first[key], (
                        folder,
                        rank,
                        key,
                        first[key],
                        row[key],
                    )
            yield group


def micro(folder):
    groups = defaultdict(list)
    max_abs = 0.0
    bad = 0
    for group in ranks(folder, "csv"):
        first = group[0]
        max_abs = max(max_abs, *(float(r["max_abs"]) for r in group))
        bad += sum(int(r["bad"]) for r in group)
        first["switch_us"] = max(float(r.get("switch_us", 0)) for r in group)
        groups[first["slots"], first["requested"]].append(
            (max(float(r["us"]) for r in group), first)
        )
    for (slots, requested), cases in groups.items():
        values, rows = zip(*cases)
        fallback = Counter(r["reason"] for r in rows if r["reason"])
        yield dict(
            suite=folder.name,
            slots=slots,
            requested=requested,
            observations=len(rows),
            fallbacks=sum(fallback.values()),
            reasons=json.dumps(fallback),
            suite_bad=bad,
            suite_max_abs=max_abs,
            dispatch_bytes=sum(int(r["dispatch_bytes"]) for r in rows),
            combine_bytes=sum(
                int(r["combine_rows"]) * 2 * int(r["hidden"]) for r in rows
            ),
            **percentiles(values, "us"),
            **percentiles(
                [r["switch_us"] for r in rows if r["switch_us"]] or [0], "switch_us"
            ),
        )


def requests(root, prefix, policies):
    for policy in policies:
        folder = root / f"{prefix}-{policy}"
        with (folder / "requests.csv").open() as f:
            rows = list(csv.DictReader(f))
        if policy == BASE:
            base = rows
        for row, ref in zip(rows, base, strict=True):
            for key in ("index", "sample", "rank", "concurrency", "prompt", "decode"):
                assert row[key] == ref[key], (folder, key)
        for c, stats in json.loads((folder / "requests.json").read_text()).items():
            pairs = [(r, b) for r, b in zip(rows, base) if r["concurrency"] == c]
            assert len(pairs) == stats["requests"]
            yield dict(
                series=prefix,
                policy=policy,
                concurrency=c,
                **stats,
                same_tokens=sum(a["tokens"] == b["tokens"] for a, b in pairs),
                same_logprobs=sum(a["logprobs"] == b["logprobs"] for a, b in pairs),
            )


def trace(folder, by_layer):
    counts = Counter()
    active = Counter()
    sparse_active = Counter()
    reasons = Counter()
    fanouts = Counter()
    errors = Counter()
    maxima = Counter()
    stages = defaultdict(list)
    layer_times = defaultdict(lambda: defaultdict(list))
    peak = 0
    dispatch = combine = ref_d = ref_c = 0
    incomplete = []
    native_rounds = 0
    for group in ranks(folder, "jsonl", incomplete):
        row = group[0]
        for r in group:
            for key in ("bad_dispatch", "partial_bits_differ", "output_bits_differ"):
                errors[key] += r.get(key, 0)
            for key in ("partial_max_abs", "output_max_abs"):
                maxima[key] = max(maxima[key], r.get(key, 0))
            errors["checked"] += int("bad_dispatch" in r)
        # Exclude the profile run and its allocation from routing statistics.
        if max(row["sizes"]) == 512:
            continue
        policy = row["backend"]
        native_rounds += int(all(r.get("native_decode", False) for r in group))
        counts[policy] += 1
        if row["fallback_reason"]:
            reasons[row["fallback_reason"]] += 1
        active[sum(row["active_rank_mask"])] += 1
        if policy != BASE:
            sparse_active[sum(row["active_rank_mask"])] += 1
        fanouts.update(dict(enumerate(row["fanout_histogram"])))
        rows = sum(sum(s) - s[i] for i, s in enumerate(row["wire_count"]))
        baseline_rows = 3 * sum(row["sizes"])
        h_bytes = row["row_bytes"] - 8 - 8 * 8  # Qwen4 int32 IDs, FP32 weights, K=8.
        ref_d += baseline_rows * (row["row_bytes"] - 8)
        ref_c += baseline_rows * h_bytes
        direct = policy == BASE or row["token_policy"] == "decode_trio"
        dispatch += rows * (row["row_bytes"] - 8 * direct)
        combine += (rows if policy in POLICIES[2:] else baseline_rows) * h_bytes
        for r in group:
            peak = max(peak, r["peak_bytes"])
            layer = layer_times[r["layer_id"], r["rank"], policy]
            for key in TIMES:
                if key in r:
                    stages[key].append(r[key])
                    layer[key].append(r[key])
    for (name, rank, policy), values in layer_times.items():
        entry = dict(
            run=folder.name,
            layer=name,
            rank=rank,
            backend=policy,
            observations=len(values["dispatch_us"]),
        )
        for key in TIMES:
            entry.update(percentiles(values[key] or [0], key))
        by_layer.append(entry)
    return dict(
        rounds=sum(counts.values()),
        trailing_dummy=incomplete,
        native_decode=native_rounds,
        backends=counts,
        reasons=reasons,
        active=active,
        sparse_active=sparse_active,
        fanout=fanouts,
        peak_bytes=peak,
        verification=dict(errors),
        max_error=maxima,
        dispatch_bytes=dispatch,
        combine_bytes=combine,
        reference_dispatch_bytes=ref_d,
        reference_combine_bytes=ref_c,
        times={k: percentiles(v, k) for k, v in stages.items()},
    )


def delay(folder):
    groups = list(ranks(folder, "jsonl"))
    for rank in range(4):
        # Each pair starts behind an external microbenchmark barrier.
        pairs = [g[rank] for g in groups]
        yield dict(
            run=folder.name,
            rank=rank,
            **percentiles([r["metadata_us"] for r in pairs[1::2]], "slot2_meta"),
            **{
                k: v
                for key in ("dispatch_us", "expert_us", "combine_us")
                for k, v in percentiles([r[key] for r in pairs], key).items()
            },
        )


def timeline(path):
    sql = """
        SELECT n.text AS stage,k.deviceId AS gpu,s.value AS kernel,
               COUNT(*) AS launches,SUM(k.end-k.start)/1000.0 AS total_us
        FROM NVTX_EVENTS n
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
          ON n.globalTid=r.globalTid AND r.start BETWEEN n.start AND n.end
        JOIN CUPTI_ACTIVITY_KIND_KERNEL k
          ON k.correlationId=r.correlationId AND (k.globalPid>>24)=(r.globalTid>>24)
        JOIN StringIds s ON k.shortName=s.id
        WHERE n.text LIKE 'EP %'
        GROUP BY stage,gpu,kernel ORDER BY stage,gpu,kernel
    """
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute(sql)]
    assert rows and {r["gpu"] for r in rows} == {0, 1}
    assert all("nccl" not in r["kernel"] or "SendRecv" in r["kernel"] for r in rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    args = parser.parse_args()
    root = args.root
    out = root / "summary"
    out.mkdir(exist_ok=True)
    save(out / "nsys.csv", timeline(root / "ep-delay.sqlite"))
    save(
        out / "delay.csv", [row for ms in (0, 20) for row in delay(root / f"delay{ms}")]
    )
    e2e = list(requests(root, "measured", (*POLICIES, "sparse_auto")))
    if (root / "fused-baseline/requests.csv").exists():
        e2e.extend(requests(root, "fused", POLICIES))
    if (root / "heldout-sparse_auto/requests.csv").exists():
        e2e.extend(requests(root, "heldout", (BASE, "sparse_auto")))
    if (root / "prefill-token_sparse/requests.csv").exists():
        e2e.extend(requests(root, "prefill", (BASE, "token_sparse")))
    if (root / "b-real-active_rank_sparse/requests.csv").exists():
        e2e.extend(requests(root, "b-real", (BASE, "active_rank_sparse")))
    save(out / "e2e.csv", e2e)
    suites = (
        "matrix",
        "stress",
        "replay",
        "fused-matrix",
        "fused-replay",
        "fused-stress",
    )
    runs = [r for name in suites if (root / name).exists() for r in micro(root / name)]
    save(out / "micro.csv", runs)
    layers = []
    traces = {}
    for folder in sorted(root.iterdir()):
        if (folder / "rank0.jsonl").exists() and (
            folder.name in ("verify", "trace-token")
            or folder.name.startswith(
                ("strictcheck-", "profile-", "relaxed-", "fusedcheck-", "bwarpcheck-")
            )
        ):
            traces[folder.name] = trace(folder, layers)
    save(out / "layers.csv", layers)
    (out / "routes.json").write_text(json.dumps(traces, indent=2) + "\n")
    assert all(r["suite_bad"] == 0 for r in runs)
    for key, run in traces.items():
        if key.startswith(("strictcheck-", "fusedcheck-", "bwarpcheck-")):
            assert run["verification"]["checked"] > 0
            for metric in ("bad_dispatch", "partial_bits_differ", "output_bits_differ"):
                assert run["verification"][metric] == 0, (key, metric)
    replay = {r["requested"]: r for r in runs if r["suite"] == "fused-replay"}
    if replay:
        paths = {}
        for policy in POLICIES[1:]:
            row = replay[policy]
            paths[policy] = dict(
                p50_us=row["us_p50"],
                p95_us=row["us_p95"],
                baseline_p50_us=replay[BASE]["us_p50"],
                baseline_p95_us=replay[BASE]["us_p95"],
                switch_us=row["switch_us_p95"],
            )
        (out / "calibration.json").write_text(
            json.dumps({"paths": paths}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
