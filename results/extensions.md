# Extending the non-neural classifier

## Protocol and conclusion

The fixed single-image rule reached 68.046% Top-1. The strongest exploratory single-image result reached 68.246%. Both improved on 6.3. Neither reached the paired ResNet-18 V1 result of 69.760%. The exploratory rule would need 758 additional net correct answers to win strictly on 50,000 images.

We used 2,000 ImageNetV2 Matched Frequency images for selection. Within each class, sort by SHA-256 of the ASCII prefix `hl-split-1:` followed by the lowercase hexadecimal image digest. Use the first two for development and the remaining eight for the 8,000-image holdout. The two sets have disjoint byte hashes. All 50,000 ImageNet validation images form the primary evaluation. Baseline results were known from the earlier study, so neither benchmark was newly collected or completely blind.

The [frozen plan](../imagenet/extension/training/plan.json) selected one rule from 396 development combinations. The [addendum](../imagenet/extension/training/addendum.json) records the switch from archived to locally recomputed 6.2 predictions and the exploratory continuous rule. The neural baselines were reused for comparison. Neither their outputs nor the filenames, labels or image hashes enter the image classifier.

## Method

1. The original 6.3 pipeline produces a 239,072-dimensional Fisher vector across nine scales. Keep clipping but omit integer rounding of that vector. Compute scores for the original centered rectangle, a 72% side-length crop chosen from border color and edge contrast, and a full image stretched to 480 by 480. Weight these views 0.50, 0.30 and 0.20.
2. Use the same visual dictionary with two published 6.3 discriminants, one fitted before the final refit and the other from the final model. Divide responses by the within-image class standard deviation. Increase the original frequency penalty and density correction by a factor of 1.25 and average both heads.
3. The fixed rule adds 1.00, 0.60, 0.42, 0.30 and 0.22 to the five classes selected by the independently computed 6.2 classifier. Rank all 1,000 classes. The continuous rule instead adds 0.4 times the standardized 6.2 scores for all classes. Development Top-1 selected that coefficient from [11 alternatives](../imagenet/extension/evaluation/dense_selection.json).
4. PyTorch and Triton perform matrix operations with automatic differentiation disabled. No neural features, teacher predictions, backpropagation or gradient optimization enter the rule. The published statistical parameters were fitted using labeled data.

## Results and ablations

| Variant | ImageNet Top-1 | ImageNet Top-5 | V2 held-out Top-1 | V2 held-out Top-5 |
|---|---:|---:|---:|---:|
| 6.2 from local images | 59.340% | 79.448% | 43.9250% | 64.9000% |
| Original 6.3 | 65.984% | 83.900% | 51.9375% | 71.3875% |
| Skip rounding | 65.994% | 83.898% | 51.8875% | 71.2750% |
| Salient crop alone | 62.890% | 81.166% | 49.1000% | 67.8375% |
| Three views, final head | 66.688% | 84.710% | 52.8250% | 72.2375% |
| Three views, both heads and corrections | 66.864% | 84.572% | 52.7125% | 72.0000% |
| Original view without rounding plus 6.2 | 67.336% | 84.966% | 53.0500% | 72.6875% |
| Two-view alternative with 6.2 | 67.920% | 85.566% | 53.1375% | 72.9500% |
| Fixed rank bonuses | 68.046% | 85.546% | 53.4875% | 73.1625% |
| Continuous scores | 68.246% | 86.210% | 53.6125% | 73.7500% |
| ResNet-18 V1 | 69.760% | 89.074% | 57.3000% | 79.9500% |

The fixed rule gained 1,962 answers and lost 931 relative to 6.3 on ImageNet. On V2 it gained 306 and lost 182. Holding the views and heads fixed, adding rank bonuses improved ImageNet by 1.182 points and V2 by 0.775. Other adjacent rows can change more than one factor.

| Top-1 comparison | ImageNet difference and 95% interval, points | V2 difference and 95% interval, points |
|---|---:|---:|
| Fixed minus 6.3 | +2.062 [1.826, 2.306] | +1.550 [1.013, 2.100] |
| Fixed minus ResNet-18 | −1.714 [−2.238, −1.200] | −3.813 [−4.838, −2.813] |
| Continuous minus 6.3 | +2.262 [2.008, 2.520] | +1.675 [1.100, 2.250] |
| Continuous minus fixed | +0.200 [0.068, 0.332] | +0.125 [−0.200, 0.450] |
| Continuous minus ResNet-18 | −1.514 [−2.026, −1.004] | −3.688 [−4.700, −2.700] |

The paired bootstrap resamples 1,000 classes with replacement 10,000 times, seed 1701. It keeps every image pair in each sampled class. The intervals condition on these predictions and omit selection and training uncertainty. They have no multiple-comparison adjustment. The continuous rule recovered about 59.9% of the original gap. Its lead over the fixed rule on V2 remains uncertain.

## Batch information and negative results

Knowing equal class proportions permits iterative proportional fitting of the whole batch. This additional information is unavailable for an arbitrary single image. The highest such score, continuous fusion with batch balancing, was 68.386% on ImageNet and 54.3125% on V2. Applying the same rank-only balancing to both arms gave 67.710% versus 69.670% on ImageNet and 52.7625% versus 57.1125% on V2. The two-view balanced rule tied ResNet-18 at 57.20% on development and fell to 54.15% on the holdout.

The frozen combination scored 55.00% during development with archived ranks and 55.10% with local ranks. The best five-fold least-squares reranker achieved 52.60%. Nearest-neighbor voting and prototypes did not improve development Top-1. After the V2 holdout analysis, a separate development-only study of 18 linear and quadratic discriminant variants peaked at 54.70%. None advanced. See [trials](../imagenet/extension/evaluation/tuning.json), [discriminants](../imagenet/extension/evaluation/discriminant.json) and [logs](../imagenet/extension/evaluation/logs/).

## Checks and limits

The original 6.2 entry point matched the public archive on 297 of 300 first choices and 230 complete ordered lists. We recomputed all 60,000 auxiliary predictions locally. The accelerated 6.2 path matched the original entry point on all 300 ordered lists. On ImageNet, switching from archived to fresh 6.2 ranks changed 187 fixed-rule top choices and reduced total hits by two. Removing the 799 byte-identical training overlaps left 33,946 fixed-rule hits, 34,046 continuous-rule hits and 34,611 ResNet-18 hits on 49,201 images.

In a separate 301-image check, direct inference and accelerated scoring agreed on all 301 fixed-rule first choices and 299 ordered lists. Continuous fusion matched on 300 first choices and 298 lists. One V2 case swapped the first two candidates. No Top-5 correctness flags changed. Aggregate metrics retain the original batched predictions.

The parameter files total approximately 186.64 MiB. This work uses expanded matrices, multiple classifiers, a stretched view and additional development data. It relaxes the [upstream protocol](https://github.com/Trinkle23897/beating-neural-nets/blob/aac624e3ac3682996f44d6da2a541bda2cda7ade/prompts/imagenet/6.3/revised.md), including the [64 MiB budget and H200 latency test](https://github.com/Trinkle23897/beating-neural-nets/blob/aac624e3ac3682996f44d6da2a541bda2cda7ade/prompts/imagenet/6.3/round-2/task.md). No equal-compute or latency win is established.

