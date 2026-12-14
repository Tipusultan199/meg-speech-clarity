"""Paired kernel regression with control residual suppression and crossed alignment."""

import numpy as np
import pandas as pd
from scipy import linalg

from study import SEED, SIZES, check

# All regularization strengths are on training kernels normalized to mean diagonal 1.
GRID = (0.1, 1.0, 10.0, 100.0)


def normalized(k, n):
    mu = k[:n].mean(axis=0)
    z = k - mu[:, None] - mu[None, :] + mu[:n].mean()
    return z / max(np.trace(z[:n, :n]) / n, 1.0e-12)


def linear(x, n):
    # Bound memory for wide sensor features.
    x = x.reshape(len(x), -1)
    a = np.zeros((len(x), len(x)))
    for i in range(0, x.shape[1], 4096):
        z = np.array(x[:, i : i + 4096], dtype=np.float64)
        z -= z[:n].mean(axis=0)
        sd = z[:n].std(axis=0)
        z /= np.where(sd > 1.0e-12, sd, 1.0)
        z[:, sd <= 1.0e-12] = 0
        a += z @ z.T
    return normalized(a, n)


def rbf(k, n):
    d = np.maximum(0, np.diag(k)[:, None] + np.diag(k)[None, :] - 2 * k)
    return normalized(np.exp(-d / max(np.median(d[:n, :n]), 1e-8)), n)


def pair_kernels(x, n):
    d = linear(x[:, 1] - x[:, 0], n)
    m = linear((x[:, 1] + x[:, 0]) / 2, n)
    # Tensor product between change and context. The change term is antisymmetric
    # before centering, the interaction gives different slopes in different contexts.
    return d, normalized(d * (1.0 + m), n)


def protect(k, train, y, strength=1.0, keep_gain=True):
    n = len(train)
    c = np.flatnonzero(train.group.values == "control")
    check(len(c) > 2, "control rows required")
    z = np.ones((len(c), 1))
    if keep_gain:
        z = np.c_[z, y[c]]
    h = np.eye(len(c)) - z @ np.linalg.pinv(z)
    a = k[:, c] @ h
    b = h @ a[c] + strength * np.eye(len(c))
    # Equivalent to a ridge penalty on control predictions not explained by control gains.
    out = k - a @ linalg.solve(b, a.T, assume_a="pos", check_finite=False)
    return normalized((out + out.T) * 0.5, n)


def cross_residual(frame, y):
    # Separate complete panels per protocol. Remove row and column means.
    s = pd.Series(y, index=range(len(y)))
    f = frame.reset_index(drop=True)
    check(
        not f.duplicated(["subject", "passage"]).any()
        and len(f) == f.subject.nunique() * f.passage.nunique(),
        "expected full training rectangle",
    )
    return (
        s
        - s.groupby(f.subject).transform("mean")
        - s.groupby([f.group, f.passage]).transform("mean")
        + s.groupby(f.group).transform("mean")
    ).to_numpy()


def mix(ks, u, n, uniform=False):
    if uniform:
        w = np.ones(len(ks)) / len(ks)
    else:
        # Kernel-target alignment against listener-by-passage interaction residuals.
        a = np.array(
            [
                max(0.0, u @ k[:n, :n] @ u)
                / (np.linalg.norm(k[:n, :n]) * np.dot(u, u) + 1.0e-15)
                for k in ks
            ]
        )
        w = (a + 1.0e-6) ** 2
        w = w / w.sum()
    return sum(wi * k for wi, k in zip(w, ks)), w


def proposed(layers, train, y, variants=True):
    n = len(train)
    us = cross_residual(train, y)
    d = []
    k = []
    filtered = []
    for li in range(layers.shape[2]):
        dl, kl = pair_kernels(layers[:, :, li, :], n)
        d.append(dl)
        k.append(kl)
        filtered.append(protect(kl, train, y))
    main, w = mix(filtered, us, n)
    out = {"paired_control": main}
    if variants:
        out.update(
            no_control=mix(k, us, n)[0],
            uniform_layers=mix(filtered, us, n, True)[0],
            no_context=mix([protect(v, train, y) for v in d], us, n)[0],
            no_gain_protection=mix(
                [protect(v, train, y, keep_gain=False) for v in k], us, n
            )[0],
            no_double_center=mix(filtered, y - y.mean(), n)[0],
            last_only=filtered[-1],
            plain_mkl=mix(d, us, n, True)[0],
        )
    return out, w


def solve_grid(k, y, alphas):
    n = len(y)
    z = k[:n, :n]
    r = y - y.mean()
    return np.stack(
        [
            k[n:, :n]
            @ linalg.solve(z + a * np.eye(n), r, assume_a="pos", check_finite=False)
            + y.mean()
            for a in alphas
        ]
    )


def offsets(train, meta, y):
    lut = pd.Series(y).groupby(train.group.to_numpy()).mean()
    return meta.group.map(lut).to_numpy()


def permuted_gain(train, y):
    rng = np.random.default_rng(SEED + 55)
    v = y.copy()
    for ids in train.groupby("subject").indices.values():
        v[ids] = np.roll(y[ids], rng.integers(1, len(ids)))
    return v


def kernel_run(f, features, tr, te, choices=None):
    """Tuning returns grids. Prediction receives fixed choices. No test outcomes accessed."""
    ix = np.r_[tr, te]
    n = len(tr)
    train = f.iloc[tr].reset_index(drop=True)
    meta = f.iloc[ix][["subject", "passage", "group"]].reset_index(drop=True)
    y = train.gain.to_numpy(float)
    offset = offsets(train, meta, y)
    y0 = y - offset[:n]
    results = {}

    def add(name, k, target=y0, off=offset, low=-5, high=5):
        al = GRID if choices is None else (choices[name],)
        p = solve_grid(k, target, al) + off[None, n:]
        results[name] = p.clip(low, high)

    def blind(name, k, target=y):
        add(name, k, target, np.zeros(len(ix)))

    for name in ("power", "trf", "qc", "omni", "random", *SIZES):
        pair = features[name][ix]
        if pair.ndim == 4:
            pair = pair[:, :, -1]
        check(
            pair.ndim == 3 and pair.shape[1] == 2,
            "pair must be item x presentation x feature",
        )
        k = linear(pair[:, 1] - pair[:, 0], n)
        add(name + "_delta", k)
        if name in ("base", "omni", "power", "trf", "random"):
            add(name + "_concat", linear(pair, n))
        if name == "base":
            add("base_rbf", rbf(k, n))
            blind("base_blind", k)
            add("before_only", linear(pair[:, 0], n))
            add("after_only", linear(pair[:, 1], n))
            # Absolute rating probes per presentation, with separate training offsets.
            for j, col in enumerate(["first", "second"]):
                r = train[col].to_numpy(float)
                o = offsets(train, meta, r)
                add("rating_" + col, linear(pair[:, j], n), r - o[:n], o, 0, 5)
                results["rating_null_" + col] = np.tile(
                    o[None, n:], (len(GRID) if choices is None else 1, 1)
                )
    # Low frequency time series, block means over 100 ms, sensors retained.
    raw = features["raw50"][ix]
    scaled = raw.reshape(*raw.shape[:-1], -1, 5).mean(-1)
    add("time_ridge", linear(scaled[:, 1] - scaled[:, 0], n))
    del raw, scaled
    a = features["base"][ix]
    for li in range(a.shape[2]):
        add(f"layer_{li + 1:02d}", linear(a[:, 1, li] - a[:, 0, li], n))
    ks, w = proposed(a, train, y)
    for name, k in ks.items():
        add(name, k)
    blind("paired_blind", ks["paired_control"])
    # Same representation, with the first reported rating added as privileged input.
    first = f.iloc[ix]["first"].to_numpy(dtype=float)[:, None]
    add("paired_plus_first", (ks["paired_control"] + linear(first, n)) / 2)
    # Full label-dependent transformation is refit in this sanity check.
    yp = permuted_gain(train, y)
    null, _ = proposed(a, train, yp, False)
    add("shifted_labels", null["paired_control"], yp - offset[:n])
    # Main-only supervised ridge without any control labels, group known at evaluation.
    main = np.flatnonzero(train.group.values == "main")
    bidx = np.r_[main, np.arange(n, len(ix))]
    kd = linear(a[bidx, 1, -1] - a[bidx, 0, -1], len(main))
    al = GRID if choices is None else (choices["main_only"],)
    results["main_only"] = solve_grid(kd, y[main], al).clip(-5, 5)
    return results, w


def select(f, x, tr, va):
    grid, _ = kernel_run(f, x, tr, va)
    choices = {}
    losses = {}
    for k, p in grid.items():
        col = (
            "first"
            if k.endswith("_first") and k.startswith("rating")
            else ("second" if k.startswith("rating") else "gain")
        )
        target = f.iloc[va][col].to_numpy()
        if k == "shifted_labels":
            # Do not tune the negative control against unshifted validation gains.
            target = permuted_gain(f.iloc[va].reset_index(drop=True), target)
        use = f.iloc[va].group.to_numpy() == "main"
        vals = abs(p[:, use] - target[None, use]).mean(1)
        choices[k] = GRID[np.argmin(vals)]
        losses[k] = vals.tolist()
    return choices, losses
