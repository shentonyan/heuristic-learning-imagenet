# Heuristic Learning on ImageNet

Can an image classifier using statistical features and closed-form fitting beat ResNet-18?

Our strongest single-image experiment reached **68.246% Top-1** on 50,000 ImageNet validation images. Jiayi Weng's original 6.3 classifier reached **65.984%** in our replication. TorchVision ResNet-18 V1 reached **69.760%** on the same images.

This independent study extends [Beating Neural Nets with Code](https://github.com/Trinkle23897/beating-neural-nets/tree/aac624e3ac3682996f44d6da2a541bda2cda7ade) by Jiayi Weng. The extensions use published statistical parameters. They do not use neural features, a teacher model, backpropagation or gradient descent. Neural classifiers appear as baselines.

The study relaxes upstream limits on model size, ensembling, aspect ratio, development data and caching. It makes no claim of an equal-compute win or an upstream leaderboard record.

## Results

| Single-image method | ImageNet Top-1 | ImageNet Top-5 | V2 holdout Top-1 | V2 holdout Top-5 |
|---|---:|---:|---:|---:|
| Weng 6.3, local replication | 65.984% | 83.900% | 51.9375% | 71.3875% |
| Fixed rank fusion | 68.046% | 85.546% | 53.4875% | 73.1625% |
| Continuous fusion, exploratory | **68.246%** | **86.210%** | **53.6125%** | **73.7500%** |
| TorchVision ResNet-18 V1 | 69.760% | 89.074% | 57.3000% | 79.9500% |

The replication used all 10,000 V2 images. The extension reserved 2,000 for development and 8,000 for evaluation. The 50,000 ImageNet validation images form the primary comparison. Continuous fusion gained 1,131 net hits over 6.3 and trailed ResNet-18 by 757. Batch balancing reached 68.386% using the additional assumption of known equal class proportions. We report this separately from single-image classification.

## Read and reproduce

* [Replication report](results/replication.md) covers the reference claims, AlexNet and ResNet-18 comparisons, input checks, overlap and latency.
* [Extension report](results/extensions.md) describes the methods, ablations, uncertainty, failed trials and limitations.
* [Research directions](results/research-directions.md) separates measured results from open hypotheses.
* [Interactive report](index.html) contains a standalone English class explorer. Open the downloaded HTML file locally to run it.
* [Reproduction guide](REPRODUCE.md) covers offline verification, score replay, new images and full GPU reproduction.

~~~sh
python -m pip install -r requirements.txt
python verify.py
~~~

For the intermediate score arrays, sign in to GitHub CLI, then run the following commands. The [scores-v1 release](https://github.com/shentonyan/heuristic-learning-imagenet/releases/tag/scores-v1) contains 75 compressed parts. The [manifest](results/score-archive.json) lists SHA-256 digests for each part and all 56 reconstructed NumPy files.

~~~sh
python restore_scores.py
python replay.py
~~~

## Repository map

The layout follows the upstream project. The extension name identifies local research and does not assign a new upstream version.

| Path | Contents |
|---|---|
| [imagenet/6.2](imagenet/6.2/) | Auxiliary reference rankings |
| [imagenet/6.3](imagenet/6.3/) | Preparation, released-model inference wrappers and paired evaluation |
| [imagenet/extension](imagenet/extension/) | Preparation, model, development studies, predictions and logs |
| [results](results/) | Reports, upstream checks, source snapshots, input hashes and release manifest |
| [verify.py](verify.py) and [build.py](build.py) | Integrity checks and interactive report generation |

Third-party image datasets and model binaries remain at their original sources. The [input manifest](results/inputs.json) and preparation scripts identify the required bytes. The upstream project, datasets and software retain their own terms. This repository is an independent study.

