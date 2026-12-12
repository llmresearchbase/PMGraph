# Task B: validity-mask filtered retraining of the attributes-only MLP baseline

Reruns `material_recovery_mlp_baseline.py`'s identical 3-seed protocol (seeds 42/43/44, same LR grid/val selection/eval) with manufacturer index 0 (`apaa.wildapricot.org`, one of the 3 validity-mask exclusions, and the only one present in any Task B split -- in TRAIN only) removed from training. The other 2 excluded manufacturers are already outside every Task B split, confirming the paper's existing claim.


| Group | Recall@5 (archived, unmasked) | Recall@5 (masked) | Delta | Recall@10 (archived) | Recall@10 (masked) | Delta |
|---|---|---|---|---|---|---|
| all | 0.5344±0.0014 | 0.5342±0.0036 | -0.0002 | 0.7292±0.0011 | 0.7285±0.0025 | -0.0007 |
| has_image | 0.5312±0.0008 | 0.5320±0.0020 | +0.0008 | 0.7284±0.0020 | 0.7291±0.0015 | +0.0007 |
| no_image | 0.5375±0.0027 | 0.5364±0.0056 | -0.0011 | 0.7299±0.0027 | 0.7278±0.0039 | -0.0021 |
