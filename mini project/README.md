# Continual Learning With Elastic Weight Consolidation for Incremental Image Classification

Working prototype.

Implements the hybrid method proposed in Section VIII of the paper of the same name, the
baselines that section names, and its evaluation protocol. The paper itself reports no experiments.

## Run the demo

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # first time only
.venv/bin/python app.py
```

Then open http://127.0.0.1:5050. Datasets download on first use (about 80 MB).

- **Classify**: add, paste or draw an image and get its label from the EWC hybrid. Choose a task to use the
  classifier as it stood at that point of its incremental training, and compare it with EWC alone and with no
  protection. It recognises handwritten digits, 10 kinds of clothing and 8 kinds of blood cell, nothing else.
- **Train**: train any method live. Each ring is one task; it fills as the network learns and drains if it forgets.
- **Recall**: draw a digit or choose a test image and see each model's answer after every task.
- **Compare**: the saved benchmark.

## From the paper to the code

    L = L_CE + alpha * L_KD + sum_i (lambda/2) * F_i * (theta_i - theta*_i)^2      (Eq. 3)

| Paper | Code (`cl/trainer.py`) |
|---|---|
| EWC penalty, accumulated importance | `_consolidate`, `_ewc_step` |
| Cheaper Fisher | `_fisher`: squared gradients of batches of 16, so 16x fewer backward passes |
| Task priority (after spWC [14]) | `_consolidate`: harder tasks weigh more |
| Distillation from the previous model | `_train_task` |
| Small embedding memory, no images | `_embedding_memory` |
| Classifier re-calibration | end of `_embedding_memory` |
| Unified protocol | `_report`, `benchmark.py` |

Baselines: fine-tuning, EWC, LwF, uniform replay, iCaRL-type, DCCIL-type (distillation + EWC +
exemplars), and joint training on all data as an upper reference.

## Choices the paper leaves open

- Two new classes per task. MNIST and Fashion-MNIST are the general benchmarks, BloodMNIST the specialised one.
- At most 1,000 training images per class, a 3-layer CNN with 64 features, 200 steps per task.
- The Fisher diagonal is scaled to mean 1, so lambda means the same thing on every dataset.
- The EWC penalty is applied as a proximal step. The objective is unchanged, but large lambda cannot diverge.
- Stored embeddings are shifted after each task to follow the changing backbone.
- iCaRL and DCCIL are re-implementations of the idea ("-type"), not the authors' code.
- Compute is CPU seconds, not GPU hours.
- lambda and alpha were tuned on validation data from MNIST and BloodMNIST (`tune.py`), one seed.

## Reproduce

```bash
.venv/bin/python tune.py --help
.venv/bin/python benchmark.py          # resumes if interrupted; writes results/summary.json
.venv/bin/python build_models.py       # retrains the models in models/ used by Classify
.venv/bin/python -m unittest discover tests
```

## Results (test set, final accuracy %, mean ± spread over 3 seeds)

| Method | MNIST | Fashion | BloodMNIST | Stored old data (MNIST) |
|---|---|---|---|---|
| Fine-tuning | 19.8 ± 0.0 | 19.9 ± 0.0 | 26.4 ± 0.0 | none |
| EWC | 18.4 ± 0.2 | 19.8 ± 0.0 | 26.8 ± 0.9 | none |
| LwF | 63.5 ± 0.6 | 31.0 ± 2.7 | 28.4 ± 0.5 | none |
| **Proposed hybrid** | **75.2 ± 2.3** | **66.0 ± 3.0** | **55.7 ± 1.2** | 25 KB of features |
| Uniform replay | 88.9 ± 1.5 | 71.4 ± 1.5 | 69.5 ± 2.7 | 153 KB of images |
| DCCIL-type | 91.9 ± 1.3 | 75.8 ± 0.9 | 72.4 ± 0.9 | 153 KB of images |
| iCaRL-type | 93.2 ± 0.6 | 76.7 ± 0.4 | 74.4 ± 1.7 | 153 KB of images |
| Joint (upper reference) | 96.3 ± 0.3 | 82.8 ± 1.3 | 82.4 ± 1.4 | all images |

- The hybrid is the best method here that stores no images. Methods that keep images still beat it.
- The cheaper Fisher took about a quarter of the CPU time of the standard one (1.3 s against 5.3 s on MNIST).
- Removing the EWC penalty or distillation from the hybrid costs only 1 to 3 points, close to the spread
  between seeds. Three seeds are too few to claim either one clearly helps.
- These are small images and a small network. Do not compare them with published CIFAR or ImageNet numbers.

## Accuracy of the ready-made Classify models (test set, one seed, after the last task)

| Model | Digits | Clothing | Blood cells |
|---|---|---|---|
| EWC hybrid (proposed) | 79.5% | 68.5% | 65.0% |
| EWC alone | 19.3% | 19.8% | 26.3% |
| No protection (fine-tuning) | 19.8% | 19.9% | 26.4% |

The hybrid uses a larger memory here (200 features per class) and every model more steps (400) than in the
benchmark above, so the two tables differ. EWC alone does not solve class-incremental learning in these tests;
the hybrid's advantage comes from combining it with distillation and the feature memory.
