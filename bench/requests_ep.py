# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream fixed ShareGPT requests against the local vLLM completions API."""

import argparse
import concurrent.futures
import csv
import json
import time
from pathlib import Path

import numpy as np
import requests


def prepare(path, large=False):
    if large:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(
            "/root/Qwen4-35B-A3B-FP8/tokenizer-compat/tokenizer.json"
        )
    data = Path(".venv/sharegpt-head.json").read_bytes().decode("utf-8", "ignore")
    pos = 1
    prompts = []
    while len(prompts) < (9 if large else 48):
        pos = data.index("{", pos)
        item, pos = json.JSONDecoder().raw_decode(data, pos)
        if not item["conversations"]:
            continue
        first = item["conversations"][0]
        if large:
            if first["from"] == "human":
                ids = tokenizer.encode(first["value"], add_special_tokens=False).ids
                if len(ids) >= 504:
                    prompts.append([item["id"], ids[:504]])
            continue
        if first["from"] == "human" and 15 <= len(first["value"]) <= 240:
            prompts.append([item["id"], first["value"]])
    path.write_text(json.dumps(prompts, ensure_ascii=False, indent=2))


def request(job):
    index, (sample_id, prompt), rank, length = job
    body = dict(
        model="qwen4",
        prompt=prompt,
        temperature=0,
        max_tokens=length,
        stream=True,
        return_token_ids=True,
        logprobs=1,
        ignore_eos=True,
        stream_options=dict(include_usage=True),
    )
    times, ids, logp = [], [], []
    with requests.Session() as session:
        session.trust_env = False
        started = time.perf_counter()
        with session.post(
            "http://127.0.0.1:8124/v1/completions",
            json=body,
            headers={"X-data-parallel-rank": str(rank)},
            stream=True,
            timeout=180,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                packet = json.loads(line[6:])
                if packet.get("usage"):
                    usage = packet["usage"]
                for choice in packet["choices"]:
                    tokens = choice.get("token_ids") or []
                    if tokens:
                        times.extend([time.perf_counter()] * len(tokens))
                        ids.extend(tokens)
                        logp.extend(choice["logprobs"]["token_logprobs"])
    assert len(ids) == usage["completion_tokens"] == length
    return dict(
        index=index,
        sample=sample_id,
        rank=rank,
        prompt=usage["prompt_tokens"],
        decode=len(ids),
        ttft_ms=1000 * (times[0] - started),
        tpot_ms=1000 * (times[-1] - times[0]) / (len(ids) - 1),
        latency_ms=1000 * (time.perf_counter() - started),
        tokens=json.dumps(ids),
        logprobs=json.dumps(logp),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--ep", type=int, choices=(4, 8), default=4)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    large = args.run.startswith("prefill-")
    path = Path("results/sharegpt-504.json" if large else "results/sharegpt.json")
    if not path.exists():
        prepare(path, large)
    prompts = json.loads(path.read_text())
    assert (
        all(c >= 1 and args.count % c == 0 for c in args.concurrency)
        and args.length >= 2
    )
    jobs = [
        (i, p, i % args.ep, args.length)
        for i, p in enumerate(prompts[args.offset : args.offset + args.count])
    ]
    assert len(jobs) == args.count
    dest = Path("results") / args.run
    dest.mkdir(parents=True, exist_ok=True)
    request((-1, prompts[-1], 0, args.length))
    rows = []
    summary = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(args.concurrency)
    ) as pool:
        for concurrency in args.concurrency:
            started = time.perf_counter()
            batch = []
            for offset in range(0, len(jobs), concurrency):
                batch.extend(pool.map(request, jobs[offset : offset + concurrency]))
            elapsed = time.perf_counter() - started
            stats = dict(
                requests=len(batch),
                seconds=elapsed,
                prompt_tok_s=sum(r["prompt"] for r in batch) / elapsed,
                decode_tok_s=sum(r["decode"] for r in batch) / elapsed,
            )
            for field in ("ttft_ms", "tpot_ms", "latency_ms"):
                for q in (50, 95, 99):
                    stats[f"{field}_p{q}"] = float(
                        np.percentile([r[field] for r in batch], q)
                    )
            for r in batch:
                r["concurrency"] = concurrency
            summary[concurrency] = stats
            print(concurrency, stats, flush=True)
            rows.extend(batch)
    with (dest / "requests.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (dest / "requests.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
