"""Unified evaluation protocol (Section VIII-C of the paper) on the held-out test set.

    python benchmark.py            all methods x datasets x seeds, plus the ablation
Finished runs are kept in results/runs.jsonl, so an interrupted run resumes.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from cl.data import DATASETS
from cl.trainer import METHODS, Config, Trainer

OUT = Path(__file__).resolve().parent / "results"
# Chosen with tune.py on the validation split.
TUNED = json.loads((OUT / "tuned.json").read_text())


def jobs(seeds):
    for d in DATASETS:
        for m in METHODS:
            for s in range(seeds):
                yield "main", dict(dataset=d, method=m, seed=s, **TUNED.get(m, {}))
    # One factor at a time around the tuned hybrid: lambda, alpha, memory (gap 3).
    base = TUNED["hybrid"]
    for d in ("mnist", "blood"):
        for s in range(seeds):
            for l in (0.0, 0.01, 1.0):
                yield "ablation", dict(dataset=d, method="hybrid", seed=s, **{**base, "lam": l})
            for a in (0.0, 4.0):
                yield "ablation", dict(dataset=d, method="hybrid", seed=s, **{**base, "alpha": a})
            for n in (5, 100):
                yield "ablation", dict(dataset=d, method="hybrid", seed=s, memory=n, **base)


def run(kind, kw):
    torch.set_num_threads(1)
    return dict(Trainer(Config(**kw)).run(), kind=kind, key=json.dumps(kw, sort_keys=True))


def summarise(rows):
    groups = {}
    for r in rows:
        c = r["config"]
        groups.setdefault((r["kind"], c["dataset"], c["method"], c["lam"], c["alpha"], c["memory"]), []).append(r)
    out = []
    for (kind, d, m, l, a, n), rs in groups.items():
        ms = lambda f: [float(np.mean([f(r) for r in rs])), float(np.std([f(r) for r in rs]))]
        out.append(dict(
            kind=kind, dataset=d, method=m, title=rs[0]["title"], lam=l, alpha=a, memory=n, seeds=len(rs),
            final_acc=ms(lambda r: r["final_acc"]), avg_acc=ms(lambda r: r["avg_acc"]), bwt=ms(lambda r: r["bwt"]),
            cpu_seconds=ms(lambda r: r["cpu_seconds"]["total"]),
            importance_seconds=ms(lambda r: r["cpu_seconds"]["importance"]),
            sample_bytes=rs[0]["memory_bytes"]["samples"],
            importance_bytes=rs[0]["memory_bytes"]["importance"],
            curve=np.mean([r["seen_acc"] for r in rs], 0).tolist()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = p.parse_args()
    log = OUT / "runs.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    want = {json.dumps(kw, sort_keys=True): (k, kw) for k, kw in jobs(a.seeds)}
    rows = [r for r in rows if r["key"] in want]
    todo = [v for k, v in want.items() if k not in {r["key"] for r in rows}]
    print(f"{len(rows)} runs cached, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, log.open("a") as f:
        for i, fut in enumerate(as_completed([ex.submit(run, *j) for j in todo]), 1):
            r = fut.result()
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            c = r["config"]
            print(f"[{i}/{len(todo)}] {c['dataset']:8}{c['method']:9} final={r['final_acc']:.3f} bwt={r['bwt']:.3f}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summarise(rows), indent=1))
