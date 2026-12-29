"""Datasets and the class-incremental task split (two new classes per task)."""
import gzip
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent / "data"
_IDX = ["train-images-idx3", "train-labels-idx1", "t10k-images-idx3", "t10k-labels-idx1"]
_URL = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "fashion": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "blood": "https://zenodo.org/records/10519652/files/bloodmnist.npz",
}
DATASETS = {
    "mnist": dict(title="MNIST (digits)", kind="general", classes=[str(i) for i in range(10)]),
    "fashion": dict(title="Fashion-MNIST", kind="general",
                    classes=["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                             "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]),
    "blood": dict(title="BloodMNIST (medical)", kind="specialised",
                  classes=["basophil", "eosinophil", "erythroblast", "immature gran.",
                           "lymphocyte", "monocyte", "neutrophil", "platelet"]),
}


def _fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def _idx(path):
    raw = gzip.open(path).read()
    ndim = raw[3]
    shape = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _raw(name):
    if name == "blood":
        z = np.load(_fetch(_URL[name], ROOT / "bloodmnist.npz"))
        tr = np.concatenate([z["train_images"], z["val_images"]])
        ytr = np.concatenate([z["train_labels"], z["val_labels"]]).ravel()
        return tr.transpose(0, 3, 1, 2), ytr, z["test_images"].transpose(0, 3, 1, 2), z["test_labels"].ravel()
    a = [_idx(_fetch(f"{_URL[name]}{n}-ubyte.gz", ROOT / name / f"{n}-ubyte.gz")) for n in _IDX]
    return a[0][:, None], a[1], a[2][:, None], a[3]


def _take(x, y, n, rng, skip=0):
    """Up to n random items per class, after skipping the first `skip`."""
    idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[skip:skip + n] for c in np.unique(y)])
    return torch.from_numpy(x[idx].copy()), torch.from_numpy(y[idx].astype(np.int64))


@lru_cache(maxsize=3)
def load(name, per_class=1000, val=100, test=300):
    """uint8 image tensors. The test set is never used for tuning; `val` comes from train."""
    x, y, xt, yt = _raw(name)
    return dict(
        train=_take(x, y, per_class, np.random.default_rng(0), skip=val),
        val=_take(x, y, val, np.random.default_rng(0)),
        test=_take(xt, yt, test, np.random.default_rng(1)),
    )


def to_float(x):
    return x.float().div_(127.5).sub_(1.0)


def tasks_for(name, per_task=2):
    n = len(DATASETS[name]["classes"])
    return [list(range(i, min(i + per_task, n))) for i in range(0, n, per_task)]
