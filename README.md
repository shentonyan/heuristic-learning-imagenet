# Heuristic Learning on ImageNet

Can an image classifier using statistical features and closed-form fitting beat ResNet-18?

Our strongest single-image experiment reached **68.246% Top-1** on 50,000 ImageNet validation images. Jiayi Weng's original 6.3 classifier reached **65.984%** in our replication. TorchVision ResNet-18 V1 reached **69.760%** on the same images.

This independent study extends [Beating Neural Nets with Code](https://github.com/Trinkle23897/beating-neural-nets/tree/aac624e3ac3682996f44d6da2a541bda2cda7ade) by Jiayi Weng. The extensions use published statistical parameters. They do not use neural features, a teacher model, backpropagation or gradient descent. Neural classifiers appear as baselines.

The study relaxes upstream limits on model size, ensembling, aspect ratio, development data and caching. It makes no claim of an equal-compute win or an upstream leaderboard record.

