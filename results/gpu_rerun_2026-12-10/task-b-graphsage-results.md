# Material-relation recovery: 3-seed (42/43/44) paired comparison

Same categories/split/fusion/val-LR-selection as the single-seed run; only training seed varies.

## Frequency baseline, per group

| group | n | Recall@5 | Recall@10 |
|---|---|---|---|
| all | 1200 | 0.4799 | 0.6766 |
| has_image | 605 | 0.4822 | 0.6770 |
| no_image | 595 | 0.4776 | 0.6762 |

## Per-seed, per-condition results

| seed | condition | LR | val R@10 | group | Recall@5 | Recall@10 |
|---|---|---|---|---|---|---|
| 42 | baseline_no_image | 5.0e-03 | 0.7173 | all | 0.5267 | 0.7232 |
| 42 | baseline_no_image | 5.0e-03 | 0.7173 | has_image | 0.5260 | 0.7241 |
| 42 | baseline_no_image | 5.0e-03 | 0.7173 | no_image | 0.5275 | 0.7224 |
| 42 | real | 1.0e-02 | 0.7291 | all | 0.5261 | 0.7299 |
| 42 | real | 1.0e-02 | 0.7291 | has_image | 0.5303 | 0.7315 |
| 42 | real | 1.0e-02 | 0.7291 | no_image | 0.5218 | 0.7284 |
| 42 | zeroed | 1.0e-02 | 0.7212 | all | 0.5147 | 0.7179 |
| 42 | zeroed | 1.0e-02 | 0.7212 | has_image | 0.5146 | 0.7200 |
| 42 | zeroed | 1.0e-02 | 0.7212 | no_image | 0.5148 | 0.7157 |
| 43 | baseline_no_image | 5.0e-03 | 0.7201 | all | 0.5280 | 0.7208 |
| 43 | baseline_no_image | 5.0e-03 | 0.7201 | has_image | 0.5285 | 0.7245 |
| 43 | baseline_no_image | 5.0e-03 | 0.7201 | no_image | 0.5276 | 0.7171 |
| 43 | real | 1.0e-02 | 0.7202 | all | 0.5283 | 0.7257 |
| 43 | real | 1.0e-02 | 0.7202 | has_image | 0.5274 | 0.7299 |
| 43 | real | 1.0e-02 | 0.7202 | no_image | 0.5293 | 0.7214 |
| 43 | zeroed | 1.0e-02 | 0.7148 | all | 0.5199 | 0.7179 |
| 43 | zeroed | 1.0e-02 | 0.7148 | has_image | 0.5208 | 0.7184 |
| 43 | zeroed | 1.0e-02 | 0.7148 | no_image | 0.5191 | 0.7175 |
| 44 | baseline_no_image | 5.0e-03 | 0.7239 | all | 0.5283 | 0.7240 |
| 44 | baseline_no_image | 5.0e-03 | 0.7239 | has_image | 0.5318 | 0.7267 |
| 44 | baseline_no_image | 5.0e-03 | 0.7239 | no_image | 0.5248 | 0.7212 |
| 44 | real | 1.0e-03 | 0.7289 | all | 0.5290 | 0.7293 |
| 44 | real | 1.0e-03 | 0.7289 | has_image | 0.5251 | 0.7306 |
| 44 | real | 1.0e-03 | 0.7289 | no_image | 0.5329 | 0.7279 |
| 44 | zeroed | 1.0e-02 | 0.7182 | all | 0.5289 | 0.7211 |
| 44 | zeroed | 1.0e-02 | 0.7182 | has_image | 0.5268 | 0.7251 |
| 44 | zeroed | 1.0e-02 | 0.7182 | no_image | 0.5309 | 0.7170 |

## Paired differences, mean +- std across seeds

- real_minus_baseline [all]: dR5=+0.0001+-0.0007  dR10=+0.0056+-0.0010
- real_minus_baseline [has_image]: dR5=-0.0012+-0.0055  dR10=+0.0056+-0.0017
- real_minus_baseline [no_image]: dR5=+0.0014+-0.0069  dR10=+0.0056+-0.0012
- real_minus_zeroed [all]: dR5=+0.0066+-0.0059  dR10=+0.0093+-0.0024
- real_minus_zeroed [has_image]: dR5=+0.0069+-0.0087  dR10=+0.0095+-0.0035
- real_minus_zeroed [no_image]: dR5=+0.0064+-0.0041  dR10=+0.0091+-0.0046
