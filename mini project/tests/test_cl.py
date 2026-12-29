import base64
import io
import time
import unittest

import numpy as np
import torch
from PIL import Image

import app as web
from cl import data
from cl.trainer import METHODS, Config, Trainer

FAST = dict(iters=20, fisher_samples=64, calib_iters=20, memory=5)


class Core(unittest.TestCase):
    def test_split_is_disjoint_and_complete(self):
        for name, d in data.DATASETS.items():
            flat = sum(data.tasks_for(name), [])
            self.assertEqual(flat, list(range(len(d["classes"]))))

    def test_validation_does_not_overlap_training(self):
        d = data.load("mnist")
        train = {x.numpy().tobytes() for x in d["train"][0]}
        same = sum(x.numpy().tobytes() in train for x in d["val"][0])
        self.assertEqual(same, 0)

    def test_every_method_runs_and_reports(self):
        for m in METHODS:
            with self.subTest(m):
                r = Trainer(Config(method=m, **FAST)).run()
                self.assertEqual([len(x) for x in r["matrix"]], [1, 2, 3, 4, 5])
                self.assertTrue(0 <= r["final_acc"] <= 1)
                self.assertEqual(r["memory_bytes"]["samples"] > 0, METHODS[m].memory != "none")

    def test_same_seed_same_result(self):
        a, b = (Trainer(Config(**FAST)).run()["matrix"] for _ in range(2))
        self.assertEqual(a, b)

    def test_hybrid_keeps_no_images(self):
        t = Trainer(Config(**FAST))
        t.run()
        self.assertEqual(tuple(t.mem_x.shape), (50, 64))

    def test_proximal_step_minimises_the_penalty(self):
        """The EWC step must solve min |p-p0|^2/(2 lr) + lam/2 F (p-a)^2."""
        t = Trainer(Config(method="ewc", lam=3.0))
        ps = list(t.model.parameters())
        p0 = [p.detach().clone() for p in ps]
        t.importance = [torch.rand_like(p) * 100 for p in ps]
        t.anchor = [torch.randn_like(p) for p in ps]
        t._ewc_step(0.2)
        for p, q, f, a in zip(ps, p0, t.importance, t.anchor):
            grad = (p - q) / 0.2 + 3.0 * f * (p - a)
            self.assertLess(float(grad.abs().max()), 1e-2)

    def test_huge_lambda_freezes_important_weights(self):
        t = Trainer(Config(method="ewc", lam=1e9))
        t.importance = [torch.ones_like(p) for p in t.model.parameters()]
        t.anchor = [torch.zeros_like(p) for p in t.model.parameters()]
        t._ewc_step(0.2)
        self.assertLess(max(float(p.detach().abs().max()) for p in t.model.parameters()), 1e-6)


class Web(unittest.TestCase):
    def setUp(self):
        self.c = web.app.test_client()

    def test_rejects_bad_input(self):
        for body in [None, [], {}, {"dataset": "nope", "method": "ewc"}, {"dataset": [], "method": "ewc"},
                     {"dataset": "mnist", "method": "ewc", "lam": "x"},
                     {"dataset": "mnist", "method": "ewc", "lam": float("nan")},
                     {"dataset": "mnist", "method": "ewc", "iters": 10 ** 9}]:
            self.assertEqual(self.c.post("/api/train", json=body).status_code, 400, body)
        for img in [None, "x", "data:,!!", "data:image/png;base64,AAAA"]:
            self.assertEqual(self.c.post("/api/predict", json=dict(dataset="mnist", image=img)).status_code, 400, img)

    def test_blank_drawing(self):
        b = io.BytesIO()
        Image.new("L", (224, 224)).save(b, "PNG")
        uri = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        r = self.c.post("/api/predict", json=dict(dataset="mnist", image=uri))
        self.assertEqual(r.status_code, 400)

    @staticmethod
    def uri(img, fmt="PNG"):
        b = io.BytesIO()
        img.save(b, fmt)
        return "data:image/x;base64," + base64.b64encode(b.getvalue()).decode()

    @staticmethod
    def photo(x, rng):
        """Dataset image -> dark object on unevenly lit, grainy paper, off-centre."""
        obj = np.asarray(Image.fromarray(x[0].numpy()).resize((260, 260), Image.BICUBIC), float) / 255
        paper = np.linspace(235, 200, 480)[None] + rng.normal(0, 4, (400, 480))
        top, left = rng.integers(20, 120), rng.integers(20, 200)
        paper[top:top + 260, left:left + 260] *= 1 - 0.8 * obj
        return Image.fromarray(paper.clip(0, 255).astype(np.uint8))

    def test_classifies_photos_of_digits_and_clothing(self):
        rng = np.random.default_rng(0)
        for d, floor in (("mnist", 0.65), ("fashion", 0.55)):
            x, y = data.load(d)["test"]
            idx = rng.choice(len(y), 100, replace=False)
            hits = 0
            for i in idx:
                r = self.c.post("/api/classify", json=dict(
                    dataset=d, image=self.uri(self.photo(x[i], rng), "JPEG")))
                hits += r.json["label"] == data.DATASETS[d]["classes"][int(y[i])]
            print(f"{d} photos: {hits}/100")
            self.assertGreaterEqual(hits / 100, floor)

    def test_classify_answers_only_with_classes_learned_so_far(self):
        for d, info in data.DATASETS.items():
            for stage, _ in enumerate(data.tasks_for(d)):
                known = {info["classes"][c] for c in sum(data.tasks_for(d)[:stage + 1], [])}
                img = self.c.get(f"/api/sample?dataset={d}").json["image"]
                r = self.c.post("/api/classify", json=dict(dataset=d, stage=stage, image=img)).json
                self.assertEqual(r["method"], "hybrid")
                self.assertEqual({x["label"] for x in r["ranking"]}, known)
                self.assertEqual(r["label"], r["ranking"][0]["label"])
                self.assertAlmostEqual(sum(x["p"] for x in r["ranking"]), 1, places=4)
                self.assertEqual([o["method"] for o in r["others"]], ["ewc", "finetune"])
                self.assertTrue({o["label"] for o in r["others"]} <= known)
                g = self.c.get(f"/api/gallery?dataset={d}&stage={stage}").json
                self.assertEqual(len(g["items"]), 12)
                self.assertTrue({x["truth"] for x in g["items"]} <= known)
        self.assertEqual(self.c.get("/api/gallery?dataset=blood&stage=4").status_code, 400)

    def test_classify_odd_images(self):
        for img, code in ((Image.new("RGB", (300, 200), "white"), 400), (Image.new("RGBA", (50, 50)), 400),
                          (Image.new("L", (1, 1)), 400)):
            r = self.c.post("/api/classify", json=dict(dataset="mnist", image=self.uri(img)))
            self.assertEqual(r.status_code, code, img)
        self.assertEqual(self.c.post("/api/classify", json=dict(dataset="mnist", stage=9)).status_code, 400)

    def test_train_then_predict(self):
        body = dict(dataset="blood", method="finetune", iters=20)
        self.assertEqual(self.c.post("/api/train", json=body).status_code, 200)
        self.assertEqual(self.c.post("/api/train", json=body).status_code, 409)
        deadline = time.time() + 90
        while (s := self.c.get("/api/status").json)["running"] and time.time() < deadline:
            time.sleep(0.2)
        self.assertIsNone(s["error"])
        self.assertEqual(s["events"][-1]["type"], "done")
        img = self.c.get("/api/sample?dataset=blood&cls=3").json
        self.assertEqual(img["label"], 3)
        r = self.c.post("/api/predict", json=dict(dataset="blood", image=img["image"])).json["results"]
        self.assertEqual(len(r[0]["steps"]), 4)
        self.assertIn(r[0]["steps"][0]["pred"], (0, 1))  # only seen classes can be answered


if __name__ == "__main__":
    unittest.main()
