# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run independent vLLM deployments on the same GPUs."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests


def benchmark(mode, label, options, count, offset, ep, length, concurrency):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 8124))
    dest = Path("results") / label
    dest.mkdir(parents=True, exist_ok=False)
    cmd = ["bash", "bench/serve.sh", mode]
    if options:
        cmd.extend(["--additional-config", json.dumps({"sparse_moe": options})])
    client = [
        sys.executable,
        "bench/requests_ep.py",
        label,
        "--count",
        str(count),
        "--offset",
        str(offset),
        "--ep",
        str(ep),
        "--length",
        str(length),
        "--concurrency",
        *map(str, concurrency),
    ]
    (dest / "command.json").write_text(json.dumps([cmd, client], indent=2))
    with (dest / "server.log").open("w") as log, requests.Session() as session:
        session.trust_env = False
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"startup failed, see {dest}/server.log")
                try:
                    if session.get("http://127.0.0.1:8124/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("vLLM did not become ready")
            print(label, "ready", flush=True)
            with (dest / "client.log").open("w") as client_log:
                subprocess.run(
                    client,
                    stdout=client_log,
                    stderr=subprocess.STDOUT,
                    timeout=600,
                    check=True,
                )
            print(label, "done", flush=True)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(45)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
                    server.wait(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("modes", nargs="+")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--ep", type=int, choices=(4, 8), default=4)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--record-routes", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relaxed", action="store_true")
    parser.add_argument("--min-token-rows", type=int, default=0)
    parser.add_argument("--token-shm", action="store_true")
    parser.add_argument("--log-token-stats", action="store_true")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    os.environ["EP_BENCH_SEED"] = str(args.seed)
    os.environ["EP_BENCH_SIZE"] = str(args.ep)
    for mode in args.modes:
        label = f"{args.prefix}-{mode}"
        options = {}
        if args.trace or args.verify or args.record_routes:
            options.update(trace_dir=str(Path("results", label)), verify=args.verify)
        if args.record_routes:
            options["record_routes"] = True
        if args.relaxed:
            options["relaxed"] = True
        if mode == "token_sparse":
            if args.token_shm:
                options["token_shm"] = True
            if args.min_token_rows:
                options["min_token_rows"] = args.min_token_rows
            if args.log_token_stats:
                options["log_token_stats"] = True
        if args.calibration:
            options["calibration"] = json.loads(args.calibration.read_text())
        benchmark(
            mode,
            label,
            options,
            args.count,
            args.offset,
            args.ep,
            args.length,
            args.concurrency,
        )
        Path("results", label, "seed.txt").write_text(f"{args.seed}\n")
