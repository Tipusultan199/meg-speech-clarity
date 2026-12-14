"""Mechanism stress test. All responses, embeddings, people and passages are simulated."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from learn import GRID, linear, offsets, proposed, solve_grid
from study import SEED, holm, interval, sign_test


def simulate(seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for phase, nm, nc, m in [
        ("train", 12, 6, 12),
        ("valid", 5, 3, 6),
        ("test", 8, 4, 8),
    ]:
        listener = rng.normal(0, 0.3, nm + nc)
        passage = rng.normal(0, 0.15, m)
        for i in range(nm + nc):
            for j in range(m):
                latent = listener[i] + passage[j] + rng.standard_normal() * 0.75
                g = "main" if i < nm else "control"
                y = (1.5 if g == "main" else 0.5) + latent + rng.normal(0, 0.35)
                blocks.append(
                    (
                        phase,
                        phase + str(i),
                        g,
                        phase + str(j),
                        latent,
                        np.clip(y, -5, 5),
                    )
                )
    f = pd.DataFrame(
        blocks, columns=["phase", "subject", "group", "passage", "latent", "gain"]
    )
    n = len(f)
    # Three synthetic layers with differing signal quality. The first two coordinates
    # carry stable gain information. Six may carry a changing nuisance association.
    delta = rng.normal(size=(n, 3, 16))
    stable = f.latent.to_numpy()
    delta[:, :, :2] += stable[:, None, None] * np.array([0.3, 1.2, 0.6])[None, :, None]
    u = rng.normal(size=n)
    mid = rng.normal(size=delta.shape)
    tr = np.flatnonzero(f.phase == "train")
    va = np.flatnonzero(f.phase == "valid")
    te = np.flatnonzero(f.phase == "test")
    rows = []
    for setting in [
        "independent",
        "stable_association",
        "reversed_association",
        "no_signal",
    ]:
        d = delta.copy()
        v = u.copy()
        if setting in ("stable_association", "reversed_association"):
            is_main = f.group == "main"
            v[is_main] = stable[is_main] + 0.2 * u[is_main]
            if setting == "reversed_association":
                v[(f.phase == "test") & is_main] *= -1
        d[:, :, 2:8] += v[:, None, None] * 1.8
        if setting == "no_signal":
            d[:, :, :2] -= (
                stable[:, None, None] * np.array([0.3, 1.2, 0.6])[None, :, None]
            )
        z = np.stack([mid - d / 2, mid + d / 2], 1)

        def predict(a, b, choices=None):
            ix = np.r_[a, b]
            train = f.iloc[a]
            y = train.gain.to_numpy()
            o = offsets(train, f.iloc[ix], y)
            m = len(a)
            ks, _ = proposed(z[ix], train, y)
            ks["base_delta"] = linear(d[ix, -1], m)
            ret = {}
            for k in (
                "paired_control",
                "no_control",
                "uniform_layers",
                "no_gain_protection",
                "plain_mkl",
                "base_delta",
            ):
                alphas = GRID if choices is None else [choices[k]]
                ret[k] = (solve_grid(ks[k], y - o[:m], alphas) + o[None, m:]).clip(
                    -5, 5
                )
            return ret

        val = predict(tr, va)
        use = f.iloc[va].group.to_numpy() == "main"
        choice = {
            k: GRID[
                np.argmin(
                    np.mean(abs(p[:, use] - f.iloc[va].gain.to_numpy()[use]), axis=1)
                )
            ]
            for k, p in val.items()
        }
        # Refit on train only. Validation is an independent synthetic panel.
        ps = predict(tr, te, choice)
        ps["protocol_median"] = np.full(
            (1, len(te)), f.iloc[tr].query("group=='main'").gain.median()
        )
        use = f.iloc[te].group.to_numpy() == "main"
        for k, p in ps.items():
            err = abs(p[0, use] - f.iloc[te].gain.to_numpy()[use])
            rows.append(
                dict(
                    scenario=setting,
                    seed=seed,
                    model=k,
                    mae=err.mean(),
                    alpha=choice.get(k, np.nan),
                )
            )
    return rows


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    data = pd.DataFrame([r for s in range(30) for r in simulate(SEED + s)])
    data.to_csv(out / "simulated_runs.csv", index=False)
    summary = data.groupby(["scenario", "model"]).mae.agg(["mean", "std", "count"])
    summary.to_csv(out / "simulated_metrics.csv")
    results = []
    for name, x in data.groupby("scenario"):
        p = x.pivot(index="seed", columns="model", values="mae")
        v = (p.no_control - p.paired_control).to_numpy()
        lo, hi = interval(np.random.default_rng(SEED).choice(v, (9999, len(v))).mean(1))
        results.append(
            dict(
                scenario=name,
                control_penalty_reduction=v.mean(),
                low=lo,
                high=hi,
                p=sign_test(v),
            )
        )
    a = pd.DataFrame(results)
    a["holm4"] = holm(a.p)
    a.to_csv(out / "simulated_ablations.csv", index=False)
    print("SIMULATED ONLY")
    print(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
