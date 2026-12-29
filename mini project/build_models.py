"""Train the ready-to-use models behind the Classify screen:  python build_models.py"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from cl.data import DATASETS
from cl.trainer import Config, Trainer

ROOT = Path(__file__).resolve().parent
MODELS = ("hybrid", "ewc", "finetune")


def build(d, m):
    torch.set_num_threads(1)
    tuned = json.loads((ROOT / "results/tuned.json").read_text()).get(m, {})
    # Bigger memory and more steps than the benchmark; chosen on validation data.
    t = Trainer(Config(dataset=d, method=m, memory=200, iters=400, calib_iters=600, **tuned))
    r = t.run()
    # One snapshot per task, so the app can classify as the model stood at any stage.
    torch.save(dict(stages=[dict(state=s["state"], seen=s["seen"]) for s in t.snapshots], channels=t.x.shape[1],
                    classes=t.n_classes, accuracy=r["seen_acc"]), ROOT / f"models/{d}-{m}.pt")
    return f"{d:8}{m:8} test accuracy {r['final_acc']:.3f}"


if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    jobs = [(d, m) for d in DATASETS for m in MODELS]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as ex:
        for line in ex.map(build, *zip(*jobs)):
            print(line, flush=True)
