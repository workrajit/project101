"""Grid search for lambda and alpha on the validation split (never the test set)."""
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from cl.trainer import Config, Trainer


def run(kw):
    torch.set_num_threads(1)
    r = Trainer(Config(split="val", **kw)).run()
    return dict(kw, final=r["final_acc"], avg=r["avg_acc"], bwt=r["bwt"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=["hybrid"])
    p.add_argument("--datasets", nargs="+", default=["mnist", "fashion", "blood"])
    p.add_argument("--lam", nargs="+", type=float, default=[0, 0.01, 0.1])
    p.add_argument("--alpha", nargs="+", type=float, default=[1, 5])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--out", default="results/tuning.jsonl")
    a = p.parse_args()
    grid = [dict(method=m, dataset=d, lam=l, alpha=al)
            for m, d, l, al in itertools.product(a.methods, a.datasets, a.lam, a.alpha)]
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        for fut in as_completed([ex.submit(run, g) for g in grid]):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r, flush=True)
