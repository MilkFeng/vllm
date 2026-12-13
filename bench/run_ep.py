# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run each independent vLLM deployment on the same four GPUs."""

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


def benchmark(mode, label, options, count, offset):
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
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--record-routes", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relaxed", action="store_true")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    os.environ["EP_BENCH_SEED"] = str(args.seed)
    for mode in args.modes:
        label = f"{args.prefix}-{mode}"
        options = {}
        if args.trace or args.verify or args.record_routes:
            options.update(trace_dir=str(Path("results", label)), verify=args.verify)
        if args.record_routes:
            options["record_routes"] = True
        if args.relaxed:
            options["relaxed"] = True
        if args.calibration:
            options["calibration"] = json.loads(args.calibration.read_text())
        benchmark(mode, label, options, args.count, args.offset)
        Path("results", label, "seed.txt").write_text(f"{args.seed}\n")
