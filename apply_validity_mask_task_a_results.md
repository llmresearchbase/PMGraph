# Task A: validity-mask filtered re-score of the archived SAGE checkpoint

No retraining, no graph rebuild/reindexing -- the archived checkpoint (experiment1_sage_checkpoint.pt) is re-scored with any test pair touching an excluded manufacturer (indices 0, 5516, 6236) or an excluded edge ((1712,58055)/(1712,58058)/(1712,58059), per manufacturer_validity_mask.pt) removed from the scoring population.


Test pairs touching the validity mask: 9 / 22518 (0.040%)


| Metric | Unmasked (archived) | Masked (filtered) | Delta |
|---|---|---|---|
| Overall AUC | 0.5998 | 0.5997 | -0.0001 |
| Overall PR-AUC | 0.5805 | 0.5805 | +0.0000 |
| Singleton AUC | 0.7346 | 0.7346 | +0.0001 |
