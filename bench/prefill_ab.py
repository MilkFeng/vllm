# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired rounds in a single local EP8 vLLM server with TokenWorker."""

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from requests_ep import request


def switch(session, mode):
    response = session.post(
        "http://127.0.0.1:8124/collective_rpc",
        json={"method": "token_mode", "args": [mode]},
        timeout=60,
    )
    response.raise_for_status()
    stats = response.json()["results"][0]
    assert stats["layers"] == 40, stats
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--prompt", type=int, default=504)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    prompts = json.loads(Path("results/sharegpt-504.json").read_text())
    jobs = [
        (i, (s, p[: args.prompt]), i, args.length)
        for i, (s, p) in enumerate(prompts[:8])
    ]
    with (
        requests.Session() as session,
        ThreadPoolExecutor(8) as pool,
        (args.dest / "requests.csv").open("w") as f,
    ):
        session.trust_env = False
        writer = None
        for concurrency in args.concurrency:
            assert 8 % concurrency == 0
            for rep in range(-1, args.rounds):
                modes = ("baseline", "token")
                if rep == -1:
                    modes = ("verify",)
                elif rep % 2:
                    modes = modes[::-1]
                for mode in modes:
                    before = switch(session, mode)
                    start = time.perf_counter()
                    rows = []
                    for offset in range(0, 8, concurrency):
                        rows.extend(
                            pool.map(request, jobs[offset : offset + concurrency])
                        )
                    seconds = time.perf_counter() - start
                    after = switch(session, "stats")
                    hits = after["hits"] - before["hits"]
                    for row in rows:
                        row.update(
                            concurrency=concurrency,
                            mode=mode,
                            rep=rep,
                            seconds=seconds,
                            hits=hits,
                        )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    f.flush()
                    print(
                        concurrency,
                        rep,
                        mode,
                        hits,
                        *[
                            round(np.median([r[k] for r in rows]), 2)
                            for k in ("ttft_ms", "latency_ms")
                        ],
                        after,
                        flush=True,
                    )
                    assert (hits > 0) == (mode != "baseline")
        switch(session, "token")


if __name__ == "__main__":
    main()
