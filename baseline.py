"""Real non-neural benchmarks, listener-level peaks, and behavioral contrasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from study import (
    HERE,
    INPUT,
    SEED,
    as_panel,
    boot_mean,
    boot_weights,
    check,
    folds,
    holm,
    interval,
    ratings,
    scores,
    sign_test,
    welch_perm,
    write_json,
)


def simple(train, test):
    """Fixed low-capacity ridge, fit without seeing test target or identity."""
    t = train.gain.to_numpy()
    baseline = np.full(len(test), t.mean())
    out = {"grand_mean": baseline, "zero": baseline * 0}
    speech = np.load(INPUT / "speech.npz")["acoustics"]

    def predict(x, xo, y):
        sc = StandardScaler().fit(x)
        return (
            Ridge(alpha=len(y))
            .fit(sc.transform(x), y)
            .predict(sc.transform(xo))
            .clip(-5, 5)
        )

    def features(f):
        x = speech[f.passage.values - 1]
        a = f["first"].to_numpy()[:, None]
        return {
            "speech": x,
            "order": f.passage.to_numpy()[:, None],
            "first_rating": a,
            "speech_first": np.c_[x, a],
        }

    x, z = features(train), features(test)
    out["speech_blind"] = predict(x["speech"], z["speech"], t)
    for key in (
        "protocol_mean",
        "protocol_median",
        "passage_mean",
        "listener_mean",
        *x,
    ):
        out[key] = np.empty(len(test))
    for group, sub in train.groupby("group"):
        ix = np.flatnonzero(test.group.values == group)
        if not len(ix):
            continue
        tr = np.flatnonzero(train.group.values == group)
        out["protocol_mean"][ix] = sub.gain.mean()
        out["protocol_median"][ix] = sub.gain.median()
        for target, col in [("passage_mean", "passage"), ("listener_mean", "subject")]:
            out[target][ix] = (
                test.iloc[ix][col]
                .map(sub.groupby(col).gain.mean())
                .fillna(sub.gain.mean())
                .to_numpy()
            )
        for key in x:
            out[key][ix] = predict(x[key][tr], z[key][ix], t[tr])
    return out


def contrast(f, name):
    main, control = [f[f.group == g] for g in ("main", "control")]
    a, b = [as_panel(z, z.gain) for z in (main, control)]
    x, y = a.mean(1), b.mean(1)
    sa, pa = boot_weights(*a.shape, 19999)
    sb, _ = boot_weights(*b.shape, 19999, seed=SEED + 1)
    v, p = welch_perm(x, y)
    wt = stats.ttest_ind(x, y, equal_var=False)
    sd = np.sqrt(
        ((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1))
        / (len(x) + len(y) - 2)
    )
    g = (1 - 3 / (4 * (len(x) + len(y)) - 9)) * (x.mean() - y.mean()) / sd
    out = []
    for label, q, m, z in [("main", x, a, sa), ("control", y, b, sb)]:
        w = stats.ttest_1samp(q, 0)
        out.append(
            dict(
                cohort=name,
                contrast=label,
                n=len(q),
                estimate=q.mean(),
                sd=q.std(ddof=1),
                effect=q.mean() / q.std(ddof=1),
                effect_type="dz",
                t=w.statistic,
                df=w.df,
                p_parametric=w.pvalue,
                p_resample=sign_test(q),
                ci_low=interval(z @ q)[0],
                ci_high=interval(z @ q)[1],
                cross_low=interval(boot_mean(m, (z, pa)))[0],
                cross_high=interval(boot_mean(m, (z, pa)))[1],
            )
        )
    fixed = interval(sa @ x - sb @ y)
    cross = interval(boot_mean(a, (sa, pa)) - boot_mean(b, (sb, pa)))
    out.append(
        dict(
            cohort=name,
            contrast="main_minus_control",
            n=len(x) + len(y),
            estimate=x.mean() - y.mean(),
            sd=sd,
            effect=g,
            effect_type="Hedges_g",
            t=v,
            df=wt.df,
            p_parametric=wt.pvalue,
            p_resample=p,
            ci_low=fixed[0],
            ci_high=fixed[1],
            cross_low=cross[0],
            cross_high=cross[1],
        )
    )
    return out


def peaks(f, outdir):
    p = pd.read_csv(INPUT / "peaks.csv")
    z = (
        p.groupby(["subject", "condition", "feature"])[["P1", "N1"]]
        .mean()
        .unstack("feature")
    )
    x = z.xs("POST", level="condition") - z.xs("PRE", level="condition")
    x.columns = [a + "_" + b for a, b in x.columns]
    dd = (
        f.groupby("subject")
        .agg(group=("group", "first"), gain=("gain", "mean"))
        .join(x, validate="1:1")
    )
    check(dd.shape == (37, 10) and not dd.isna().any().any(), "peak alignment")
    dd.to_csv(outdir / "listener_deltas.csv")
    i = dd.group == "main"
    sa, _ = boot_weights(25, 1, 19999)
    sb, _ = boot_weights(12, 1, 19999, seed=SEED + 1)
    rows = []
    for col in x:
        a, b = dd.loc[i, col].to_numpy(), dd.loc[~i, col].to_numpy()
        v, p0 = welch_perm(a, b)
        low, high = interval(sa @ a - sb @ b)
        r, pr = stats.spearmanr(a, dd.loc[i, "gain"])
        rows.append(
            dict(
                peak=col,
                main=a.mean(),
                control=b.mean(),
                difference=a.mean() - b.mean(),
                low=low,
                high=high,
                welch_t=v,
                p_permutation=p0,
                rho_main=r,
                p_rho_asymptotic=pr,
            )
        )
    res = pd.DataFrame(rows)
    res["holm8"] = holm(res.p_permutation)
    res["holm_rho8"] = holm(res.p_rho_asymptotic)
    res.to_csv(outdir / "peak_contrasts.csv", index=False)
    # These aggregate rows may only predict one mean per listener.
    preds = []
    for pid, row in dd.iterrows():
        train = dd.drop(index=pid)
        item = {"subject": pid, "group": row.group, "gain": row.gain}
        for name, cols in [
            ("peaks", list(x)),
            ("group_and_peaks", ["is_main"] + list(x)),
        ]:
            tmp = dd.assign(is_main=i.astype(int))
            scale = StandardScaler().fit(tmp.drop(index=pid)[cols])
            model = Ridge(alpha=10.0).fit(
                scale.transform(tmp.drop(index=pid)[cols]), train.gain
            )
            item[name] = model.predict(scale.transform(tmp.loc[[pid], cols]))[0]
        item.update(
            mean=train.gain.mean(),
            protocol_mean=train[train.group == row.group].gain.mean(),
        )
        preds.append(item)
    pr = pd.DataFrame(preds)
    pr.to_csv(outdir / "peak_loo_predictions.csv", index=False)
    result = []
    for group, sub in [("both", pr), *list(pr.groupby("group"))]:
        for col in ["mean", "protocol_mean", "peaks", "group_and_peaks"]:
            result.append(
                dict(sample=group, model=col, n=len(sub), **scores(sub.gain, sub[col]))
            )
    pd.DataFrame(result).to_csv(outdir / "peak_loo_metrics.csv", index=False)


def run(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    f = ratings()
    c = pd.DataFrame(contrast(f, "matched") + contrast(ratings(True), "all_sheets"))
    c["holm3_per_cohort"] = np.r_[holm(c.p_resample[:3]), holm(c.p_resample[3:])]
    c.to_csv(outdir / "behavioral_contrasts.csv", index=False)
    summary = (
        f.assign(up=f.gain > 0, same=f.gain == 0, down=f.gain < 0)
        .groupby("group")
        .agg(
            listeners=("subject", "nunique"),
            pairs=("gain", "size"),
            before=("first", "mean"),
            after=("second", "mean"),
            gain=("gain", "mean"),
            up=("up", "mean"),
            same=("same", "mean"),
            down=("down", "mean"),
        )
    )
    summary.to_csv(outdir / "ratings_summary.csv")
    # Ordinal sensitivity: fractions of strict gains for each person.
    d = (
        f.assign(up=f.gain > 0, down=f.gain < 0)
        .groupby(["group", "subject"])[["up", "down"]]
        .mean()
    )
    a, b = [d.loc[g, "up"].values for g in ["main", "control"]]
    v, p = welch_perm(a, b)
    write_json(
        outdir / "ordinal_sensitivity.json",
        dict(
            main_up=a.mean(),
            control_up=b.mean(),
            difference=a.mean() - b.mean(),
            t=v,
            p_perm=p,
        ),
    )
    peaks(f, outdir)
    tables = []
    predictions = []
    for protocol in ("cross", "listener", "passage"):
        items = []
        for name, it, io in folds(f, protocol):
            item = f.iloc[io].copy().assign(fold=name, split=protocol)
            for k, y in simple(f.iloc[it], f.iloc[io]).items():
                item[k] = y
            items.append(item)
        pred = pd.concat(items).sort_index()
        check(pred.index.equals(f.index), "OOF rows")
        predictions.append(pred)
        for group, a in pred.groupby("group"):
            base = as_panel(a, abs(a.gain - a.protocol_mean))
            w = boot_weights(*base.shape)
            for model in pred.columns[len(f.columns) + 2 :]:
                m = as_panel(a, abs(a.gain - a[model]))
                lo, hi = interval(boot_mean(m, w))
                dl, du = interval(boot_mean(base - m, w))
                tables.append(
                    dict(
                        split=protocol,
                        group=group,
                        model=model,
                        **scores(a.gain, a[model]),
                        mae_lo=lo,
                        mae_hi=hi,
                        mae_reduction=base.mean() - m.mean(),
                        reduction_lo=dl,
                        reduction_hi=du,
                    )
                )
    pd.DataFrame(tables).to_csv(outdir / "baseline_metrics.csv", index=False)
    pd.concat(predictions).to_csv(outdir / "baseline_predictions.csv", index=False)
    from sensitivity import extra

    extra(f, pd.concat(predictions), outdir)
    print(summary.round(4))
    print(c[["contrast", "estimate", "ci_low", "ci_high", "p_resample"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results")
    run(ap.parse_args().out)
