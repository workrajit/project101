"""Class-incremental training: the paper's hybrid (Eq. 3) and its baselines.

    L = L_CE + alpha * L_KD + sum_i (lambda/2) * F_i * (theta_i - theta*_i)^2

Every method shares the network, data order, optimiser and number of gradient
steps, so differences come from the continual-learning mechanism itself.
"""
import copy
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from . import data
from .model import FEAT, SmallCNN


@dataclass(frozen=True)
class Spec:
    title: str
    ewc: bool = False
    fisher_batch: int = 1      # 1 = standard per-sample Fisher; >1 = cheaper estimate
    kd: bool = False
    memory: str = "none"       # none | images | embeddings
    herding: bool = False
    nme: bool = False          # nearest-mean-of-exemplars prediction
    new_only_ce: bool = False  # new-task CE does not suppress old logits
    joint: bool = False


METHODS = {
    "finetune": Spec("Fine-tuning"),
    "ewc": Spec("EWC alone", ewc=True),
    "lwf": Spec("LwF", kd=True, new_only_ce=True),
    "replay": Spec("Uniform replay", memory="images"),
    "icarl": Spec("iCaRL-type", kd=True, memory="images", herding=True, nme=True),
    "dccil": Spec("DCCIL-type", ewc=True, kd=True, memory="images", herding=True, nme=True),
    "hybrid": Spec("EWC hybrid (proposed)", ewc=True, fisher_batch=16, kd=True, memory="embeddings",
                   new_only_ce=True),
    "joint": Spec("Joint (upper reference)", joint=True),
}


@dataclass
class Config:
    dataset: str = "mnist"
    method: str = "hybrid"
    lam: float = 0.1           # consolidation strength (lambda)
    alpha: float = 1.0         # distillation strength (alpha)
    memory: int = 20           # stored items per class
    iters: int = 200           # gradient steps per task
    batch: int = 64
    lr: float = 0.02
    clip: float = 2.0          # gradient-norm clip, same for every method
    seed: int = 0
    split: str = "test"        # "val" when tuning
    fisher_samples: int = 512
    temperature: float = 2.0
    calib_iters: int = 150     # head-only steps (hybrid)


class Trainer:
    def __init__(self, cfg, on_event=None):
        self.cfg, self.spec = cfg, METHODS[cfg.method]
        self.emit = on_event or (lambda **k: None)
        self.g = torch.Generator().manual_seed(cfg.seed)
        d = data.load(cfg.dataset)
        self.x, self.y = d["train"]
        self.xe, self.ye = d[cfg.split]
        self.tasks = data.tasks_for(cfg.dataset)
        self.n_classes = sum(map(len, self.tasks))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.model = SmallCNN(self.x.shape[1], self.n_classes)
        self.importance = self.anchor = self.teacher = None
        self.mem_x, self.mem_y = None, None
        self.proto = None
        self.seen = []
        self.snapshots = []
        self.cost = dict(train=0.0, importance=0.0, memory=0.0)

    # ---------- helpers ----------
    def _rand(self, n, k):
        return torch.randint(n, (k,), generator=self.g)

    def _mask(self, logits, classes):
        m = torch.full((self.n_classes,), float("-inf"))
        m[classes] = 0
        return logits + m

    @torch.no_grad()
    def _feats(self, x, model=None):
        model = model or self.model
        return torch.cat([model.features(data.to_float(b)) for b in x.split(512)])

    def _timed(self, key, fn, *a):
        t = time.process_time()
        out = fn(*a)
        self.cost[key] += time.process_time() - t
        return out

    # ---------- main loop ----------
    def run(self):
        R, seen_acc = [], []
        for t, classes in enumerate(self.tasks):
            self.old, self.seen = list(self.seen), self.seen + classes
            pool = self.seen if self.spec.joint else classes
            idx = torch.isin(self.y, torch.tensor(pool)).nonzero().ravel()
            x, y = self.x[idx], self.y[idx]
            self._timed("train", self._train_task, t, x, y)
            if self.spec.memory != "none":
                self._timed("memory", self._update_memory, x, y, classes)
            if self.spec.ewc and t < len(self.tasks) - 1:
                self._timed("importance", self._consolidate, x, y)
            if self.spec.kd:
                self.teacher = copy.deepcopy(self.model).eval()
            row, acc = self._evaluate(t)
            R.append(row)
            seen_acc.append(acc)
            self.snapshots.append(dict(
                state=copy.deepcopy(self.model.state_dict()), seen=list(self.seen),
                proto=None if self.proto is None else self.proto.clone()))
            self.emit(type="task", task=t, row=row, acc=acc)
        return self._report(R, seen_acc)

    def _train_task(self, t, x, y):
        c, s, m = self.cfg, self.spec, self.model
        opt = torch.optim.SGD(m.parameters(), lr=c.lr, momentum=0.9)
        replay = self.mem_x is not None
        for i in range(c.iters):
            n_mem = c.batch // 2 if replay and s.memory == "images" else 0
            j = self._rand(len(x), c.batch - n_mem)
            xb, yb = x[j], y[j]
            if n_mem:
                k = self._rand(len(self.mem_x), n_mem)
                xb, yb = torch.cat([xb, self.mem_x[k]]), torch.cat([yb, self.mem_y[k]])
            xb = data.to_float(xb)
            f = m.features(xb)
            logits = m.head(f)
            if replay and s.memory == "embeddings":
                # Stored embeddings enter at the classifier, balanced against new images.
                k = self._rand(len(self.mem_x), c.batch)
                old = F.cross_entropy(self._mask(m.head(self.mem_x[k].float()), self.seen), self.mem_y[k])
                ce = [k for k in self.seen if k not in self.old] if s.new_only_ce else self.seen
                loss = (F.cross_entropy(self._mask(logits, ce), yb) + old) / 2
            else:
                ce = [k for k in self.seen if k not in self.old] if s.new_only_ce else self.seen
                loss = F.cross_entropy(self._mask(logits, ce), yb)
            if s.kd and self.teacher is not None:
                T = c.temperature
                with torch.no_grad():
                    p = F.softmax(self.teacher(xb)[:, self.old] / T, 1)
                kd = F.kl_div(F.log_softmax(logits[:, self.old] / T, 1), p, reduction="batchmean")
                loss = loss + c.alpha * T * T * kd
            opt.zero_grad()
            loss.backward()
            # Large alpha multiplies the KD gradient by alpha*T^2 and can diverge without this.
            torch.nn.utils.clip_grad_norm_(m.parameters(), c.clip)
            opt.step()
            if self.importance is not None:
                self._ewc_step(c.lr / 0.1)  # lr / (1 - momentum)
            if i % 20 == 0 or i == c.iters - 1:
                self.emit(type="step", task=t, step=i + 1, iters=c.iters, loss=float(loss))

    @torch.no_grad()
    def _ewc_step(self, lr):
        """Exact proximal step on the quadratic EWC penalty. Same objective as adding
        it to the loss, but stable for any lambda (a plain step diverges once
        lr*lambda*F > 2, which a few high-Fisher weights easily reach)."""
        for p, w, a in zip(self.model.parameters(), self.importance, self.anchor):
            k = lr * self.cfg.lam * w
            p.copy_((p + k * a) / (1 + k))

    # ---------- consolidation ----------
    def _fisher(self, x, y):
        """Diagonal empirical Fisher. With batches of size B, B*(mean grad)^2 estimates
        the same diagonal near an optimum using B times fewer backward passes."""
        B, n = self.spec.fisher_batch, min(self.cfg.fisher_samples, len(x))
        idx = torch.randperm(len(x), generator=self.g)[:n]
        params = list(self.model.parameters())
        out = [torch.zeros_like(p) for p in params]
        hits, passes = 0, 0
        for j in idx.split(B):
            logits = self._mask(self.model(data.to_float(x[j])), self.seen)
            hits += int((logits.argmax(1) == y[j]).sum())
            for o, g in zip(out, torch.autograd.grad(F.cross_entropy(logits, y[j]), params)):
                o += g * g * len(j)
            passes += 1
        mean = sum(o.sum() for o in out) / sum(o.numel() for o in out)
        # Unit mean makes lambda comparable across tasks and datasets.
        return [o / (mean + 1e-12) for o in out], hits / n

    def _consolidate(self, x, y):
        new, acc = self._fisher(x, y)
        # Hybrid: harder tasks get more protection (task priority, after spWC).
        w = 1 + (1 - acc) if self.cfg.method == "hybrid" else 1.0
        if self.importance is None:
            self.importance = [w * f for f in new]
        else:
            self.importance = [a + w * f for a, f in zip(self.importance, new)]
        self.anchor = [p.detach().clone() for p in self.model.parameters()]

    # ---------- memory ----------
    def _update_memory(self, x, y, classes):
        feats = self._feats(x)
        if self.spec.memory == "embeddings":
            self._embedding_memory(x, y, feats, classes)
            return
        xs, ys = [], []
        for k in classes:
            idx = (y == k).nonzero().ravel()
            pick = self._herd(feats[idx]) if self.spec.herding else \
                torch.randperm(len(idx), generator=self.g)[:self.cfg.memory]
            xs.append(x[idx[pick]])
            ys.append(y[idx[pick]])
        old = [] if self.mem_x is None else [(self.mem_x, self.mem_y)]
        self.mem_x = torch.cat([a for a, _ in old] + xs)
        self.mem_y = torch.cat([b for _, b in old] + ys)
        if self.spec.nme:
            f = F.normalize(self._feats(self.mem_x))
            self.proto = torch.zeros(self.n_classes, FEAT)
            for k in self.seen:
                self.proto[k] = F.normalize(f[self.mem_y == k].mean(0), dim=0)

    def _herd(self, f):
        f = F.normalize(f)
        mu, total, chosen = f.mean(0), torch.zeros(f.shape[1]), []
        for i in range(min(self.cfg.memory, len(f))):
            d = ((mu - (total + f) / (i + 1)) ** 2).sum(1)
            if chosen:
                d[chosen] = float("inf")
            j = int(d.argmin())
            chosen.append(j)
            total += f[j]
        return torch.tensor(chosen)

    def _embedding_memory(self, x, y, feats, classes):
        """Store features, never images; then re-calibrate the classifier on them."""
        if self.mem_x is not None:
            # The backbone moved, so shift stored embeddings by the drift that
            # nearby current-task samples show between old and new backbone.
            before = self._feats(x, self.teacher)
            m = self.mem_x.float()
            d = torch.cdist(m, before) ** 2
            w = F.softmax(-d / (d.median() * 0.1 + 1e-6), 1)
            self.mem_x = F.relu(m + w @ (feats - before)).half()
        n = self.cfg.memory
        picks = [(y == k).nonzero().ravel() for k in classes]
        picks = torch.cat([p[torch.randperm(len(p), generator=self.g)[:n]] for p in picks])
        new_x, new_y = feats[picks].half(), y[picks]
        self.mem_x = new_x if self.mem_x is None else torch.cat([self.mem_x, new_x])
        self.mem_y = new_y if self.mem_y is None else torch.cat([self.mem_y, new_y])
        if self.old:
            opt = torch.optim.SGD(self.model.head.parameters(), lr=self.cfg.lr, momentum=0.9)
            z = self.mem_x.float()
            for _ in range(self.cfg.calib_iters):
                k = self._rand(len(z), self.cfg.batch)
                loss = F.cross_entropy(self._mask(self.model.head(z[k]), self.seen), self.mem_y[k])
                opt.zero_grad()
                loss.backward()
                opt.step()

    # ---------- evaluation ----------
    @torch.no_grad()
    def _evaluate(self, t):
        f = self._feats(self.xe)
        pred = scores(self.model, f, self.seen, self.proto).argmax(1)
        ok = pred == self.ye
        row = [float(ok[torch.isin(self.ye, torch.tensor(c))].float().mean()) for c in self.tasks[:t + 1]]
        seen = torch.isin(self.ye, torch.tensor(self.seen))
        self.confusion = torch.bincount(self.ye[seen] * self.n_classes + pred[seen],
                                        minlength=self.n_classes ** 2).view(self.n_classes, -1).tolist()
        return row, float(ok[seen].float().mean())

    def _report(self, R, seen_acc):
        T = len(R)
        size = lambda ts: sum(t.numel() * t.element_size() for t in ts) if ts is not None else 0
        return dict(
            config=asdict(self.cfg), title=self.spec.title, matrix=R, seen_acc=seen_acc,
            final_acc=seen_acc[-1], avg_acc=sum(seen_acc) / T,
            bwt=sum(R[-1][k] - R[k][k] for k in range(T - 1)) / (T - 1),
            cpu_seconds=dict(self.cost, total=sum(self.cost.values())),
            memory_bytes=dict(
                samples=0 if self.mem_x is None else size([self.mem_x]),
                importance=size(self.importance) + size(self.anchor),
                teacher=size(self.teacher.parameters()) if self.teacher else 0),
            confusion=self.confusion)


@torch.no_grad()
def scores(model, feats, seen, proto=None):
    """Class scores restricted to classes seen so far (no task label is given)."""
    s = F.normalize(feats) @ proto.T * 10 if proto is not None else model.head(feats)
    m = torch.full((s.shape[1],), float("-inf"))
    m[seen] = 0
    return s + m
