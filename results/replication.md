# Replication of the 6.3 ImageNet classifier

## Question and scope

[Jiayi Weng's essay](https://trinkle23897.github.io/beating-neural-nets/) describes several experiments. Our pixel-level reproduction covers the 1,000-class ImageNet task at [upstream commit aac624e3ac36](https://github.com/Trinkle23897/beating-neural-nets/tree/aac624e3ac3682996f44d6da2a541bda2cda7ade). The line count in the headline refers to a compact inference program. A trained visual vocabulary, compressed statistical parameters, preparation code and fitting procedures are also required. The author presents the work as a personal project.

We recomputed predictions from the released statistical parameters and ran two TorchVision classifiers on the same images. The public training metadata cover 1,281,167 files. We did not independently train on all those files or recreate the original code search. The [upstream verification logs](upstream-checks/) cover other tasks by checking existing records. They do not establish that we reran those tasks.

## Count every image

| Classifier | ImageNet Top-1 | ImageNet Top-5 | V2 full Top-1 | V2 full Top-5 |
|---|---:|---:|---:|---:|
| Published 6.3 predictions | 32,997 / 65.994% | 41,948 / 83.896% | 5,212 / 52.12% | 7,143 / 71.43% |
| Local 6.3 inference | 32,992 / 65.984% | 41,950 / 83.900% | 5,212 / 52.12% | 7,144 / 71.44% |
| TorchVision AlexNet V1 | 28,277 / 56.554% | 39,544 / 79.088% | 4,349 / 43.49% | 6,712 / 67.12% |
| TorchVision ResNet-18 V1 | 34,880 / 69.760% | 44,537 / 89.074% | 5,728 / 57.28% | 7,990 / 79.90% |

ImageNet validation has 50,000 images, 50 per class. This first experiment used all 10,000 Matched Frequency images, 10 per class. The [follow-up](extensions.md) splits V2 into development and holdout sets.

The local classifier gained 7,979 correct answers and lost 3,264 against AlexNet on ImageNet. It gained 3,843 and lost 5,731 against ResNet-18. These shifts correspond to +9.430 and −3.776 percentage points. The analogous V2 differences were +8.63 and −5.16 points. All comparisons match by image. The class intervals in [summary.json](../imagenet/6.3/evaluation/summary.json) use the average of the 1,000 class differences and 1.96 times their standard error. They exclude training and selection uncertainty.

## Reproducibility and overlap

* Independent TensorFlow validation labels agreed with all 50,000 entries in the official devkit after synset mapping. Recounting the published predictions gave 29,648 correct for 6.2 and 32,997 for 6.3. See [label checks](../imagenet/6.3/preparation/labels/).
* For 49,999 validation files and all V2 images the reference file hashes matched. The exceptional CMYK file ILSVRC2012_val_00019877.JPEG came from the checksum-verified validation tar. We recorded [both digests](../imagenet/6.3/evaluation/hash_diff.json) and used the local bytes. Excluding it left 32,991 local and 32,996 published 6.3 correct answers.
* Local and published 6.3 top choices matched on 49,944 validation images and 9,988 V2 images. All five classes matched in order on 48,177 and 9,639. The aggregate result reproduced closely despite some changes in individual predictions.
* The [training manifest audit](../imagenet/6.3/evaluation/manifest.json) identified 799 validation filenames with 797 distinct byte hashes matching training images under different class labels. Removing them left 49,201 images and Top-1 rates of 66.946% for 6.3, 57.052% for AlexNet and 70.346% for ResNet-18. No V2 hash matched the training archive. The audit does not detect resized or otherwise modified duplicates.
* The training partitions contained 1,245,167 fit images, 16,000 development images and 20,000 extra images. These are distinct from the later V2 development split.

## Timing and sensitivity to batching

We kept the expanded 6.3 projection in memory for the full scoring pass and batched at most four equal-shape inputs. The single-image audit used the original entry point, 80 warm-ups and random subsets of 500 per dataset with seed 1701. Latencies in milliseconds include preprocessing and synchronization from decoded RGB. Hardware was an NVIDIA RTX 5070.

| Method | ImageNet median | ImageNet P95 | V2 median | V2 P95 |
|---|---:|---:|---:|---:|
| 6.3 | 75.264 | 96.083 | 72.554 | 103.736 |
| AlexNet | 9.055 | 13.650 | 9.482 | 13.944 |
| ResNet-18 | 13.859 | 19.890 | 12.494 | 19.619 |

The single-image 6.3 top choice matched the batched choice on 500 of 500 validation images and 497 of 500 V2 images. Extra diagnostics selected difficult or discrepant cases separately. The timing sample excludes those extra cases. Different hardware, precision and input paths can affect rankings and latency. See the [per-image files](../imagenet/6.3/evaluation/runs/), [environment](../imagenet/6.3/evaluation/runs/env.json) and [reproduction steps](../REPRODUCE.md).

