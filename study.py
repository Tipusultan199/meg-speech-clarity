"""Pair-level data contracts and crossed inference shared by both analyses."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
SEED = 17491
SIZES = ("xtiny", "tiny", "small", "base")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(f):
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    tmp = Path(str(path) + ".new")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )
    os.replace(tmp, path)


def save_npz(path, **kw):
    tmp = Path(str(path) + ".new")
    with tmp.open("wb") as f:
        np.savez(f, **kw)
    os.replace(tmp, path)


def ratings(full=False):
    f = pd.read_csv(INPUT / "paired.csv")
    if not full:
        f = f[f.in_peaks == 1]
    f = f.sort_values(["subject", "passage"]).reset_index(drop=True)
    check(
        f.groupby("group").subject.nunique().to_dict()
        == dict(main=27 if full else 25, control=12),
        "cohort",
    )
    check((f.second - f["first"]).equals(f.gain), "gain")
    check(
        np.array_equal(f.passage, np.tile(np.arange(1, 37), len(f) // 36)),
        "passage order",
    )
    check(
        (f.groupby("subject").size() == 36).all()
        and f.groupby("subject").group.nunique().max() == 1,
        "subject cross-over",
    )
    return f


def folds(f, kind="cross", ns=5, npas=4, seed=SEED):
    """The held out sets intersect for test. Their union is removed from training."""
    check(kind in ("cross", "listener", "passage"), "unknown split")
    gen = np.random.default_rng(seed)
    people = [[] for _ in range(ns)]
    for _, g in f.groupby("group"):
        for a, b in zip(
            people, np.array_split(gen.permutation(sorted(g.subject.unique())), ns)
        ):
            a.extend(b)
    blocks = np.array_split(np.sort(f.passage.unique()), npas)
    hits = np.zeros(len(f), int)
    for i, pp in enumerate(people if kind != "passage" else [None]):
        for j, bb in enumerate(blocks if kind != "listener" else [None]):
            p = f.subject.isin(pp).to_numpy() if pp is not None else None
            q = f.passage.isin(bb).to_numpy() if bb is not None else None
            train = np.flatnonzero(
                ~((False if p is None else p) | (False if q is None else q))
            )
            test = np.flatnonzero(
                (True if p is None else p) & (True if q is None else q)
            )
            check(len(train) > 0 and len(test) > 0, "empty split")
            for col, use in (("subject", p), ("passage", q)):
                if use is not None:
                    check(
                        set(f.iloc[train][col]).isdisjoint(f.iloc[test][col]),
                        "split leakage",
                    )
            hits[test] += 1
            yield f"{kind}_{i}_{j}", train, test
    check((hits == 1).all(), "incomplete or duplicate predictions")


def holm(ps):
    p = np.asarray(ps, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adj


def interval(vals):
    return tuple(map(float, np.quantile(vals, [0.025, 0.975])))


def as_panel(frame, values):
    tmp = frame[["subject", "passage"]].assign(v=np.asarray(values))
    z = tmp.pivot(index="subject", columns="passage", values="v").to_numpy()
    check(np.isfinite(z).all(), "missing crossed cell")
    return z


def boot_weights(n, d, b=9999, seed=SEED):
    rng = np.random.default_rng(seed)
    a = rng.multinomial(n, np.full(n, 1 / n), size=b) / n
    c = rng.multinomial(d, np.full(d, 1 / d), size=b) / d
    return a, c


def boot_mean(mat, w):
    a, c = w
    return ((a @ mat) * c).sum(1)


def sign_test(delta, seed=SEED, b=49999):
    """Monte Carlo sign flips of whole listeners. Approximate under symmetry."""
    v = np.asarray(delta, float).reshape(-1)
    s = 2 * np.random.default_rng(seed).integers(0, 2, (b, len(v)), dtype=np.int8) - 1
    return float((1 + np.count_nonzero(abs(s @ v) >= abs(v.sum()) - 1.0e-12)) / (b + 1))


def welch_perm(x, y, seed=SEED, b=49999):
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    def t(a, b):
        return (a.mean(-1) - b.mean(-1)) / np.sqrt(
            a.var(-1, ddof=1) / a.shape[-1] + b.var(-1, ddof=1) / b.shape[-1] + 1.0e-30
        )

    r = np.random.default_rng(seed)
    v = np.r_[x, y]
    n = len(x)
    z = r.permuted(np.broadcast_to(v, (b, len(v))), axis=1)
    ts = t(x, y)
    return float(ts), float(
        (1 + np.count_nonzero(abs(t(z[:, :n], z[:, n:])) >= abs(ts) - 1.0e-12))
        / (b + 1)
    )


def scores(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    check(y.shape == p.shape and np.isfinite(p).all(), "invalid prediction")
    return dict(
        mae=float(abs(y - p).mean()),
        rmse=float(np.sqrt(np.mean((y - p) ** 2))),
        bias=float((p - y).mean()),
        r2=float(1 - np.mean((p - y) ** 2) / np.var(y))
        if np.var(y) > 1e-14
        else np.nan,
        pearson=float(np.corrcoef(y, p)[0, 1])
        if y.std() > 1e-9 and p.std() > 1e-9
        else np.nan,
    )
