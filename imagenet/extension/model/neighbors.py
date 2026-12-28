"""Optional transductive correction on an unordered collection of test images.

This heuristic uses no labels, file metadata, target frequencies, model fitting
or derivatives.  Every image's result can depend on the other images in its
batch.  Compare on the same pool and scoring protocol for every classifier.

    g = build(logits, k=16)
    b = bonus(logits, g, k=8)
    scores = apply(logits, b, strength=0.25)

The graph sends one-hop and optional two-hop class votes. It removes the
two-hop path returning to the source image. The local-consistency idea is
inspired by Zhou et al. (NeurIPS 2003) and Ziko et al. (ICML 2020).
This is an independent heuristic and makes no assumption of balanced classes.
For a CPU with NumPy/OpenBLAS, set OPENBLAS_NUM_THREADS before starting Python.
"""
from typing import NamedTuple

import numpy as np


class Graph(NamedTuple):
    index: np.ndarray        # N x (max_k + 1), including one cutoff entry
    sim: np.ndarray          # in descending order


def _matrix(a):
    a = np.asarray(a)
    if a.ndim != 2 or min(a.shape) == 0 or a.dtype.kind not in "fi":
        raise ValueError("Expected a nonempty numeric matrix")
    return a


def _rows(n, block):
    for i in range(0, n, block):
        yield slice(i, min(n, i + block))


def _standardized(a):
    z = np.array(a, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite input")
    z -= z.mean(1, keepdims=True)
    scale = np.sqrt(np.einsum("ij,ij->i", z, z)[:, None] / z.shape[1])
    z /= np.maximum(scale, 1e-8)
    return z


def _directions(a, is_logits, clip, max_dim):
    n, d = a.shape
    h = min(d, max_dim)
    f = np.empty((n, h), np.float32)
    if d > h:
        # Signed folding of feature coordinates. Signs do not depend on rows.
        signs = np.random.default_rng(1701).choice(
            np.array([-1, 1], np.float32), d)
        end = (d // h) * h
    for sl in _rows(n, max(1, min(1024, 4_000_000 // d))):
        if is_logits:
            x = _standardized(a[sl])
            if clip is not None:
                np.clip(x, -clip, clip, out=x)
        else:
            x = np.array(a[sl], dtype=np.float32, order="C", copy=True)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite features")
        if d > h:
            x *= signs
            f[sl] = x[:, :end].reshape(len(x), -1, h).sum(1)
            if end < d:
                f[sl, :d-end] += x[:, end:]
        else:
            f[sl] = x
    # Geometry only. Center each channel on the unlabeled collection.
    f -= f.mean(0, dtype=np.float64).astype(np.float32)
    norm = np.sqrt(np.einsum("ij,ij->i", f, f))
    f /= np.maximum(norm, 1e-8)[:, None]
    return f


def build(logits, features=None, k=16, *, block=192, max_dim=1024, clip=3.0):
    """Make a reusable cosine kNN graph in bounded memory.

    With no features supplied the graph uses clipped, row-standardized logits.
    Optional aligned dense or memory-mapped features replace that geometry.
    Dimensions over max_dim are compressed with fixed signed coordinate folding.
    Complexity O(N^2 * min(D, max_dim)), space O(N * min(D, max_dim) + N*block).
    """
    logits = _matrix(logits)
    a = logits if features is None else _matrix(features)
    n = len(logits)
    if len(a) != n or min(k, block, max_dim) < 1 or (clip is not None and clip <= 0):
        raise ValueError("Feature rows or graph settings invalid")
    f = _directions(a, features is None, clip, max_dim)
    width = min(k + 1, n)
    ids = np.empty((n, width), np.int32)
    sim = np.empty((n, width), np.float32)
    for sl in _rows(n, block):
        scores = f[sl] @ f.T
        scores[np.arange(len(scores)), np.arange(sl.start, sl.stop)] = -np.inf
        # Copy the short tail so no N x block index buffer stays alive.
        best = np.argpartition(scores, n-width, axis=1)[:, -width:].copy()
        values = np.take_along_axis(scores, best, axis=1)
        order = np.argsort(-values, axis=1)
        ids[sl] = np.take_along_axis(best, order, axis=1)
        sim[sl] = np.take_along_axis(values, order, axis=1)
        del scores
    return Graph(ids, sim)


def _edges(g, k, temperature):
    n = len(g.index)
    k = min(k, n-1)
    if k >= g.index.shape[1]:
        raise ValueError("Graph has too few stored neighbors for requested k")
    ids, sim, threshold = g.index[:, :k], g.sim[:, :k], g.sim[:, k]
    # Exclude the entire cutoff tie to avoid choosing neighbors by row index.
    good = (sim > 0) & (sim > threshold[:, None] + 2e-6)
    mutual = sim > threshold[ids] + 2e-6
    weight = np.exp((sim - sim[:, :1]) / temperature)
    weight *= good
    weight[~mutual] *= .25
    weight /= np.maximum(1e-12, weight.sum(1, keepdims=True))
    return ids, weight


def _messages(ids, weights, x):
    out = np.zeros_like(x)
    for sl in _rows(len(x), 512):
        for j in range(ids.shape[1]):
            out[sl] += x[ids[sl, j]] * weights[sl, j:j+1]
    return out


def bonus(logits, graph, k=8, *, beta=1.35, temperature=.08, two_hop=.25, scale=20.):
    """Return a dimensionless evidence matrix. Vary strength without rebuilding.

    Seeds use softmax(beta * row-standardized logits). A row-stochastic graph
    A sends one-step votes A P and two-step votes (A^2 - diag(A^2)) P.
    Aggregate with relative weight two_hop, then compress using log1p.
    """
    x = _matrix(logits)
    n = len(x)
    if (len(graph.index) != n or k < 1 or min(temperature, beta) <= 0 or
            min(two_hop, scale) < 0):
        raise ValueError("Graph size or propagation settings invalid")
    if n == 1:
        return np.zeros(x.shape, np.float32)
    ids, w = _edges(graph, k, temperature)
    seed = np.empty(x.shape, np.float32)
    for sl in _rows(n, 512):
        z = _standardized(x[sl])
        z -= z.max(1, keepdims=True)
        np.exp(z * beta, out=z)
        seed[sl] = z / z.sum(1, keepdims=True)
    vote = _messages(ids, w, seed)
    if two_hop > 0:
        # The reverse-edge lookup is only O(N*k^2) and uses bounded space.
        for sl in _rows(n, 512):
            sub = ids[sl]
            rev = ids[sub] == np.arange(sl.start, sl.stop)[:, None, None]
            back = (w[sl] * (rev * w[sub]).sum(2)).sum(1, keepdims=True)
            # Write the combined result into seed to avoid a third dense matrix.
            second = -seed[sl] * back
            for j in range(sub.shape[1]):
                second += vote[sub[:, j]] * w[sl, j:j+1]
            seed[sl] = (vote[sl] + two_hop * np.maximum(0, second)) / (
                1. + two_hop * (1. - np.minimum(1., back)))
        vote = seed
    vote *= np.float32(scale)
    np.log1p(vote, out=vote)
    return vote


def apply(logits, evidence, strength=.25):
    """Add graph votes in units of each example's original logit deviation."""
    a, b = _matrix(logits), _matrix(evidence)
    if a.shape != b.shape:
        raise ValueError("Evidence shape differs from logits")
    y = np.empty(a.shape, np.float32)
    for sl in _rows(len(a), 512):
        x = np.asarray(a[sl], dtype=np.float32)
        y[sl] = x + strength * x.std(1, keepdims=True) * b[sl]
    return y


def refine(logits, features=None, k=8, strength=.25, *, beta=1.35,
           temperature=.08, two_hop=.25, scale=20., block=192,
           max_dim=1024, clip=3.0):
    """Convenience wrapper. Returns float32 scores, with no input mutation."""
    g = build(logits, features, k=k, block=block, max_dim=max_dim, clip=clip)
    b = bonus(logits, g, k=k, beta=beta, temperature=temperature,
              two_hop=two_hop, scale=scale)
    return apply(logits, b, strength)


def _self_test():
    rng = np.random.default_rng(91)
    x = rng.standard_normal((125, 30), dtype=np.float32)
    x[1:4] = x[0]
    x[-1] = 0.
    saved = x.copy()
    v = rng.standard_normal((len(x), 187), dtype=np.float32)
    perm = rng.permutation(len(x))
    for features in [None, v]:
        opts = dict(k=7, max_dim=64, block=24)
        a = refine(x, features, **opts)
        b = refine(x[perm], None if features is None else features[perm], **opts)
        np.testing.assert_allclose(a[perm], b, atol=2e-5, rtol=1e-5)
        assert np.isfinite(a).all()
        np.testing.assert_equal(a[-1], x[-1])
    np.testing.assert_equal(x, saved)
    np.testing.assert_equal(refine(x[:1]), x[:1])
    np.testing.assert_equal(refine(x, strength=0), x)
    np.testing.assert_equal(refine(x, np.ones((len(x), 4))), x)
    duplicate = np.repeat(np.eye(5, dtype=np.float32), len(x)//5, axis=0)
    np.testing.assert_equal(refine(x, duplicate, k=5), x)
    np.testing.assert_equal(refine(x[perm], duplicate[perm], k=5), x[perm])
    # Independent dense verification of the two-hop expression.
    g = build(x, k=11)
    idx, w = _edges(g, 7, .08)
    mat = np.zeros((len(x), len(x)), dtype=np.float64)
    mat[np.arange(len(x))[:, None], idx] = w
    np.testing.assert_equal(mat.diagonal(), 0.)
    y = np.exp(1.35 * _standardized(x))
    y /= y.sum(1, keepdims=True)
    z = mat @ mat
    diag = z.diagonal().copy()
    np.fill_diagonal(z, 0.)
    dense = np.log1p(20 * ((mat + .25*z) @ y) / (1 + .25*(1-diag[:,None])))
    np.testing.assert_allclose(bonus(x, g, k=7), dense, atol=1e-5)
    print("PASS: row permutations, cutoff ties, finite outputs, unchanged inputs, dense two-hop reference")


if __name__ == "__main__":
    _self_test()
