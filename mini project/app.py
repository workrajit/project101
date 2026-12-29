"""Web demo:  python app.py  ->  http://127.0.0.1:5050"""
import base64
import io
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

from cl import data
from cl.model import SmallCNN
from cl.trainer import METHODS, Config, Trainer, scores

HERE = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.json.sort_keys = False  # keep datasets and methods in their defined order
TUNED = json.loads((HERE / "results/tuned.json").read_text())
torch.set_num_threads(2)  # more threads only add overhead on a network this small
lock = threading.Lock()
READY = ("hybrid", "ewc", "finetune")  # models saved by build_models.py; the first gives the label
# One training at a time. `runs` keeps the latest finished model per (dataset, method).
job = dict(running=False, error=None, events=[], config=None)
runs = {}


class BadInput(ValueError):
    pass


@app.errorhandler(BadInput)
def bad(e):
    return jsonify(error=str(e)), 400


def number(body, key, default, lo, hi, cast=float):
    try:
        v = cast(body.get(key, default))
    except (TypeError, ValueError, OverflowError):
        raise BadInput(f"{key} must be a number")
    if not lo <= v <= hi:
        raise BadInput(f"{key} must be between {lo} and {hi}")
    return v


def choice(body, key, options):
    v = body.get(key)
    if not isinstance(v, str) or v not in options:
        raise BadInput(f"unknown {key}")
    return v


def payload():
    b = request.get_json(silent=True)
    if not isinstance(b, dict):
        raise BadInput("expected a JSON object")
    return b


def png(x):
    a = x.permute(1, 2, 0).numpy()
    buf = io.BytesIO()
    Image.fromarray(a[..., 0] if a.shape[2] == 1 else a).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return send_from_directory(HERE / "web", "index.html")


@app.get("/api/info")
def info():
    p = HERE / "results/summary.json"
    return jsonify(
        datasets={k: dict(v, tasks=data.tasks_for(k)) for k, v in data.DATASETS.items()},
        methods={k: dict(title=v.title, ewc=v.ewc, kd=v.kd, memory=v.memory, **TUNED.get(k, {}))
                 for k, v in METHODS.items()},
        summary=[dict(r, title=METHODS[r["method"]].title)
                 for r in (json.loads(p.read_text()) if p.exists() else [])])


@app.post("/api/train")
def train():
    b = payload()
    cfg = Config(dataset=choice(b, "dataset", data.DATASETS), method=choice(b, "method", METHODS),
                 lam=number(b, "lam", 0.1, 0, 1000), alpha=number(b, "alpha", 1, 0, 10),
                 memory=number(b, "memory", 20, 1, 200, int), iters=number(b, "iters", 200, 20, 1000, int),
                 seed=number(b, "seed", 0, 0, 10 ** 6, int))
    with lock:
        if job["running"]:
            return jsonify(error="A model is already training"), 409
        job.update(running=True, error=None, events=[], config=vars(cfg).copy())
    threading.Thread(target=_work, args=(cfg,), daemon=True).start()
    return jsonify(ok=True)


def _work(cfg):
    try:
        t = Trainer(cfg, lambda **k: job["events"].append(k))
        report = t.run()
        runs[(cfg.dataset, cfg.method)] = (t, report)
        job["events"].append(dict(type="done", report=report))
    except Exception as e:  # shown to the user, and re-raised into the server log
        job["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        job["running"] = False


@app.get("/api/status")
def status():
    since = max(0, request.args.get("since", 0, int))
    running = job["running"]  # read before events so the final event is never missed
    ev = job["events"][since:]
    return jsonify(running=running, error=job["error"], config=job["config"], events=ev, next=since + len(ev),
                   trained=[dict(dataset=d, method=m) for d, m in runs])


@app.get("/api/sample")
def sample():
    d = choice(request.args, "dataset", data.DATASETS)
    x, y = data.load(d)["test"]
    c = request.args.get("cls", -1, int)
    idx = (y == c).nonzero().ravel() if c >= 0 else torch.arange(len(y))
    if not len(idx):
        raise BadInput("unknown class")
    i = int(idx[torch.randint(len(idx), (1,))])
    return jsonify(image=png(x[i]), label=int(y[i]))


def clean(img):
    """Grey photo or drawing -> bright object on black, like the training images."""
    a = np.asarray(ImageOps.autocontrast(img), float)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(edge) > 127:  # light background, e.g. ink on paper
        a, edge = 255 - a, 255 - edge
    floor = np.median(edge) + 40  # drop paper texture and soft shadows
    a = np.clip((a - floor) / max(a.max() - floor, 1), 0, 1) * 255
    return Image.fromarray(a.astype(np.uint8))


def decode(d, uri):
    """Browser image -> uint8 tensor shaped like the dataset."""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
        img = img.convert("RGB" if d == "blood" else "L")
    except (AttributeError, IndexError, ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
        raise BadInput("could not read that image")
    if img.size != (28, 28):
        if d == "blood":
            img = ImageOps.fit(img, (28, 28), Image.LANCZOS)
        else:
            img = clean(img)
            box = img.point(lambda v: 255 if v > 30 else 0).getbbox()
            if not box:
                raise BadInput("There is nothing in that image to classify")
            img = img.crop(box)
            # MNIST: 20px digit centred by mass. Fashion-MNIST: item fills the frame.
            k = (20 if d == "mnist" else 28) / max(img.size)
            img = img.resize([max(1, round(s * k)) for s in img.size], Image.LANCZOS)
            cx, cy = img.width / 2, img.height / 2
            if d == "mnist":
                a = np.asarray(img, float)
                cy, cx = (np.indices(a.shape) * a).sum((1, 2)) / a.sum()
            out = Image.new("L", (28, 28))
            out.paste(img, (min(max(round(14 - cx), 0), 28 - img.width), min(max(round(14 - cy), 0), 28 - img.height)))
            img = out
    a = np.array(img)
    return torch.from_numpy(a[None] if a.ndim == 2 else a.transpose(2, 0, 1).copy())


@lru_cache(maxsize=None)
def ready(d, m):
    """Per-task snapshots of a model saved by build_models.py."""
    s = torch.load(HERE / f"models/{d}-{m}.pt", weights_only=True)
    nets = []
    for stage in s["stages"]:
        net = SmallCNN(s["channels"], s["classes"])
        net.load_state_dict(stage["state"])
        nets.append((net.eval(), stage["seen"]))
    return nets, s["accuracy"]


def probabilities(d, m, stage, x):
    """Class probabilities from model `m` as it stood after learning task `stage`."""
    try:
        nets, accuracy = ready(d, m)
    except FileNotFoundError:
        raise BadInput("The models have not been built yet. Run: python build_models.py")
    net, seen = nets[stage]
    with torch.no_grad():
        return scores(net, net.features(data.to_float(x)), seen).softmax(1), accuracy[stage]


def stage_of(source, d):
    last = len(data.tasks_for(d)) - 1
    return number(source, "stage", last, 0, last, int)


@app.post("/api/classify")
def classify():
    """Label one image with the EWC hybrid, and show what the other models would say."""
    b = payload()
    d = choice(b, "dataset", data.DATASETS)
    stage, x = stage_of(b, d), decode(d, b.get("image"))
    names, out = data.DATASETS[d]["classes"], []
    for m in READY:
        p, accuracy = probabilities(d, m, stage, x[None])
        k = int(p[0].argmax())
        out.append(dict(method=m, title=METHODS[m].title, label=names[k], confidence=float(p[0, k]), accuracy=accuracy))
        if m == READY[0]:
            seen = sum(data.tasks_for(d)[:stage + 1], [])
            ranking = sorted((dict(label=names[i], p=float(p[0, i])) for i in seen), key=lambda r: -r["p"])
    return jsonify(**out[0], ranking=ranking, others=out[1:], seen_as=png(x))


@app.get("/api/gallery")
def gallery():
    """Random test images of the classes learned so far, with predicted and true labels."""
    d = choice(request.args, "dataset", data.DATASETS)
    stage = stage_of(request.args, d)
    x, y = data.load(d)["test"]
    pool = torch.isin(y, torch.tensor(sum(data.tasks_for(d)[:stage + 1], []))).nonzero().ravel()
    i = pool[torch.randperm(len(pool))[:12]]
    names, rows = data.DATASETS[d]["classes"], {m: probabilities(d, m, stage, x[i]) for m in READY}
    return jsonify(
        accuracy=[dict(method=m, title=METHODS[m].title, accuracy=a) for m, (_, a) in rows.items()],
        items=[dict(image=png(x[j]), label=names[k], truth=names[int(y[j])])
               for j, k in zip(i, rows[READY[0]][0].argmax(1).tolist())])


@app.post("/api/predict")
def predict():
    """What did each trained model answer after every task? Shows forgetting on one image."""
    b = payload()
    d = choice(b, "dataset", data.DATASETS)
    x = decode(d, b.get("image"))
    out = []
    for (ds, m), (t, _) in list(runs.items()):
        if ds != d:
            continue
        net, steps = type(t.model)(t.x.shape[1], t.n_classes), []
        for s in t.snapshots:
            net.load_state_dict(s["state"])
            with torch.no_grad():
                p = scores(net, net.features(data.to_float(x[None])), s["seen"], s["proto"]).softmax(1)[0]
            steps.append(dict(pred=int(p.argmax()), conf=float(p.max())))
        out.append(dict(method=m, title=METHODS[m].title, steps=steps))
    return jsonify(results=out, seen_as=png(x))


if __name__ == "__main__":
    app.run("127.0.0.1", 5050, threaded=True)
