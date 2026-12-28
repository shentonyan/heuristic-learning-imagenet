"""Unlabeled, batch-dependent postprocessing of N-by-C discriminant scores.

The module receives only the complete score matrix (larger is better). It has
no image, label, filename, model, seed, or sample-order input. It is deliberately
separate from the single-image policy. Do not pool development and test rows.

    for name, out in candidates(scores, balanced=True):
        y_hat = out.argmax(axis=1)
    out = calibrate(scores, "prototype")

Use balanced_* only on a batch whose true class proportions are known a
priori to be uniform. The balanced algorithms use that fact, with no per-image
assignments supplied. A partial shard of an archive need not be balanced.
Return values are scores in the original units, not probabilities. NumPy only.
"""
import numpy as np

_BLOCK = 1024
_PROTOTYPE = {"prototype_weak": 0.10, "prototype": 0.25,
              "prototype_strong": 0.50}
_IPF = {"balanced_soft": (0.70, 1.0), "balanced_ipf": (0.45, 1.0),
        "balanced_half": (0.45, 0.5), "balanced_sharp": (0.24, 1.0)}
_JOINT = {"balanced_prototype": (0.45, 1.0),
          "balanced_prototype_sharp": (0.24, 1.0)}
PRIOR_FREE = tuple(_PROTOTYPE)
BALANCED = tuple(_IPF) + tuple(_JOINT)


def _blocks(n):
    for i in range(0, n, _BLOCK):
        yield slice(i, min(i + _BLOCK, n))


def _check(scores):
    x = np.asarray(scores, dtype=np.float32, order="C")
    if x.ndim != 2 or min(x.shape) < 2:
        raise ValueError("Expected at least two rows and two classes")
    for s in _blocks(len(x)):
        if not np.isfinite(x[s]).all():
            raise ValueError("All scores must be finite")
    return x


def _scale(x):
    # Shared score unit for different models. Row offsets have no effect.
    variances = np.empty(len(x), dtype=np.float64)
    for s in _blocks(len(x)):
        variances[s] = x[s].var(axis=1, dtype=np.float64)
    return max(float(np.sqrt(variances.mean())), 1e-12)


def _kernel(x, temperature, normalize=False):
    k = np.empty_like(x)
    for s in _blocks(len(x)):
        v = k[s]
        np.subtract(x[s], x[s].max(axis=1, keepdims=True), out=v)
        v /= temperature
        # Retain nonzero support even for very peaked rows.
        np.maximum(v, -45.0, out=v)
        np.exp(v, out=v)
        if normalize:
            v /= v.sum(axis=1, keepdims=True)
    return k


def _offset(x, temperature, max_steps=60, tolerance=2e-4):
    """Iterative proportional fitting (Sinkhorn scaling), no gradient steps.

    Scale exp(scores / temperature) to row mass 1 and column mass N/C.
    Only C additive offsets are needed for subsequent argmax and top-k.
    Returns offsets, final maximum relative column error, and step count.
    Row-normalizing the final scores at this temperature recovers the soft
    assignment, up to the numerical exponent floor used above. Hard predictions
    are *not* constrained to have exactly N/C items per class.
    """
    n, c = x.shape
    target = n / c
    k = _kernel(x, temperature)
    v = np.ones(c, dtype=np.float32)
    for step in range(1, max_steps + 1):
        u = np.reciprocal(k @ v)
        denom = k.T @ u
        error = float(np.max(np.abs(denom * v / target - 1.0)))
        if error <= tolerance or step == max_steps:
            break
        v = target / denom
        v /= v.mean(dtype=np.float64)
    bias = np.log(v.astype(np.float64))
    return ((bias - bias.mean()) * temperature).astype(np.float32), error, step


def _context(x, scale):
    """Leave-one-out agreement with class-specific off-class score patterns.

    Each image's vector f is its row-standardized, clipped score profile
    centered across the batch then normalized. Pseudo-memberships q are soft
    and do not require any class quota. For class c, use a weighted prototype
    of all other rows, with coordinate c masked. Algebraically subtract each
    row's own contribution, including the diagonal masking term. Divide by
    effective membership plus a support penalty, then standardize and clip.
    This never creates the N-by-N image similarity matrix.
    """
    n, c = x.shape
    f = np.empty_like(x)
    for s in _blocks(n):
        v = f[s]
        np.subtract(x[s], x[s].mean(axis=1, keepdims=True), out=v)
        rms = np.sqrt(np.einsum("ij,ij->i", v, v) / c)
        v /= np.maximum(rms[:, None], 1e-12)
        np.clip(v, -2.5, 3.0, out=v)
    f -= f.mean(axis=0, dtype=np.float64).astype(np.float32)
    fnorm = np.sqrt(np.einsum("ij,ij->i", f, f))
    f /= np.maximum(fnorm[:, None], 1e-12)
    fnorm2 = np.einsum("ij,ij->i", f, f)
    q = _kernel(x, 0.45 * scale, normalize=True)
    p = q.T @ f
    np.fill_diagonal(p, 0.0)
    mass = q.sum(axis=0, dtype=np.float64).astype(np.float32)
    penalty = max(1.5, 0.2 * n / c)
    row_var = np.empty(n, dtype=np.float32)
    # The old q rows are not needed after the self-term subtraction.
    for s in _blocks(n):
        z = f[s] @ p.T
        z -= q[s] * (fnorm2[s, None] - np.square(f[s]))
        z /= mass[None, :] - q[s] + penalty
        z -= z.mean(axis=1, keepdims=True)
        row_var[s] = np.einsum("ij,ij->i", z, z) / c
        q[s] = z
    denom = np.sqrt(0.6 * row_var + 0.4 * row_var.mean(dtype=np.float64))
    q /= np.maximum(denom[:, None], 1e-8)
    np.clip(q, -4.0, 4.0, out=q)
    return q


def _balanced_variants(x, scale, specs, chosen):
    cache = {}
    for name, (tau, strength) in specs.items():
        if name in chosen:
            if tau not in cache:
                cache[tau] = _offset(x, tau * scale)[0]
            yield name, x + strength * cache[tau]


def candidates(scores, balanced=False, names=None):
    """Yield one independent float32 score matrix at a time in preset order.

    names may be any subset of PRIOR_FREE and, when balanced=True, BALANCED.
    Consume each result before advancing. Holding all returned arrays in a
    list is unnecessary and increases memory use. For large jobs set BLAS
    threads before importing NumPy, e.g. OPENBLAS_NUM_THREADS=4.
    """
    allowed = PRIOR_FREE + (BALANCED if balanced else ())
    if isinstance(names, str):
        names = (names,)
    chosen = frozenset(allowed if names is None else names)
    if not chosen or chosen.difference(allowed):
        raise ValueError("Choose from " + ", ".join(allowed))
    x = _check(scores)
    scale = _scale(x)
    if balanced and chosen.intersection(BALANCED) and len(x) % x.shape[1]:
        raise ValueError("The balanced presets require N divisible by C")
    if chosen.intersection(_PROTOTYPE) or chosen.intersection(_JOINT):
        z = _context(x, scale)
        for name, strength in _PROTOTYPE.items():
            if name in chosen:
                y = np.multiply(z, scale * strength)
                y += x
                yield name, y
                del y
        if chosen.intersection(_JOINT):
            z *= scale * _PROTOTYPE["prototype"]
            z += x
            yield from _balanced_variants(z, scale, _JOINT, chosen)
        del z
    yield from _balanced_variants(x, scale, _IPF, chosen)


def calibrate(scores, name="prototype"):
    """Run only one preset. A 'balanced_' name opts into the uniform prior."""
    return next(candidates(scores, balanced=name in BALANCED, names=(name,)))[1]


def _self_test():
    # Synthetic scores only. Tests require no data path or external inputs.
    rng = np.random.default_rng(1701)
    x = rng.standard_normal((256, 16), dtype=np.float32)
    x += np.linspace(-0.4, 0.4, 16)
    original = x.copy()
    rp = rng.permutation(len(x))
    cp = rng.permutation(x.shape[1])
    for name, y in candidates(x, balanced=True):
        v = calibrate(x[rp][:, cp], name)
        np.testing.assert_allclose(y[rp][:, cp], v, atol=3e-5, rtol=3e-5)
        assert y.dtype == np.float32 and np.isfinite(y).all()
        assert not np.shares_memory(y, x)
    np.testing.assert_array_equal(x, original)
    scale = _scale(x)
    bias, error, steps = _offset(x, scale * 0.45)
    q = _kernel(x + bias, scale * 0.45, normalize=True)
    assert error < 2.1e-4 and np.max(np.abs(q.sum(axis=0) / 16 - 1)) < 2.1e-4
    for _, y in candidates(np.ones((10, 5)), balanced=True):
        np.testing.assert_allclose(y, 1)
    print("synthetic checks passed; IPF relative error", error, "steps", steps)


if __name__ == "__main__":
    _self_test()
