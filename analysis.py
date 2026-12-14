"""Group-aware exploratory inference on paired, out-of-fold predictions."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from study import (
    SEED,
    SIZES,
    as_panel,
    boot_mean,
    boot_weights,
    check,
    holm,
    interval,
    scores,
    sign_test,
)


def centered(z):
    return z - z.mean(0, keepdims=True) - z.mean(1, keepdims=True) + z.mean()


def panels(a, model):
    label = {
        "rating_null_first": "first",
        "rating_first": "first",
        "rating_null_second": "second",
        "rating_second": "second",
    }.get(model, "gain")
    return as_panel(a, a[label]), as_panel(a, a[model]), label


def summarize(df, folder):
    columns = list(df.columns)[list(df.columns).index("split") + 1 :]
    result = []
    listener = []
    for (split, g), a in df.groupby(["split", "group"]):
        ids = sorted(a.subject.unique())
        w = boot_weights(len(ids), a.passage.nunique())
        for k in columns:
            if k == "main_only" and g != "main":
                continue
            y, p, label = panels(a, k)
            err = abs(y - p)
            m = scores(y.ravel(), p.ravel())
            lo, hi = interval(boot_mean(err, w))
            result.append(
                dict(
                    split=split,
                    group=g,
                    target=label,
                    model=k,
                    mae_low=lo,
                    mae_high=hi,
                    **m,
                    centered_r=scores(centered(y).ravel(), centered(p).ravel())[
                        "pearson"
                    ],
                )
            )
            for uid, ei in zip(ids, err.mean(1)):
                listener.append(
                    dict(
                        split=split, group=g, target=label, model=k, subject=uid, mae=ei
                    )
                )
    report = pd.DataFrame(result)
    report.to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(listener).to_csv(folder / "listener_metrics.csv", index=False)
    return report


def compare(df, folder):
    a = df.query("group=='main' and split=='cross'")
    w = boot_weights(a.subject.nunique(), a.passage.nunique())
    tests = []

    def add(family, test, reference):
        y, p, t = panels(a, test)
        z, q, b = panels(a, reference)
        check(t == b and np.array_equal(y, z), "contrast targets")
        d = abs(q - y) - abs(p - y)
        l = d.mean(1)
        lo, hi = interval(boot_mean(d, w))
        tests.append(
            dict(
                family=family,
                test=test,
                reference=reference,
                mae_reduction=l.mean(),
                low=lo,
                high=hi,
                win_fraction=np.mean(l > 0),
                p_signflip=sign_test(l),
                dz=l.mean() / l.std(ddof=1) if l.std(ddof=1) > 1e-12 else np.nan,
            )
        )

    for ref in [
        "protocol_median",
        "protocol_mean",
        "speech",
        "time_ridge",
        "power_delta",
        "trf_delta",
        "cnn",
        "transformer",
        "omni_delta",
        "random_delta",
        "base_delta",
        "base_concat",
        "base_rbf",
        "plain_mkl",
        "selected_layer",
        "main_only",
    ]:
        add("primary", "paired_control", ref)
    for ref in [
        "no_control",
        "no_gain_protection",
        "no_context",
        "uniform_layers",
        "no_double_center",
        "last_only",
        "before_only",
        "after_only",
        "shifted_labels",
        "qc_delta",
    ]:
        add("component", "paired_control", ref)
    for ref in [
        "protocol_mean",
        "random_delta",
        "omni_delta",
        "trf_delta",
        "time_ridge",
    ]:
        add("UBM", "base_delta", ref)
    for t in ["first", "second"]:
        add("rating", "rating_" + t, "rating_null_" + t)
    for m in ("first_rating", "speech_first"):
        add("extra_input", "paired_plus_first", m)
    for k in [k for k in a if k.startswith("layer_")]:
        add("layers", k, "protocol_mean")
    for i, m in enumerate(SIZES):
        for ref in SIZES[:i]:
            add("scaling", m + "_delta", ref + "_delta")
    b = pd.DataFrame(tests)
    b["holm_within_family"] = b.groupby("family").p_signflip.transform(
        lambda x: holm(x.values)
    )
    b["holm_all"] = holm(b.p_signflip)
    b.to_csv(folder / "contrasts.csv", index=False)
    return b


def group_gap(df, folder):
    data = []
    for name, z in df.groupby("split"):
        a, b = [z[z.group == g] for g in ("main", "control")]
        wa = boot_weights(a.subject.nunique(), a.passage.nunique())
        wb = (
            boot_weights(b.subject.nunique(), b.passage.nunique(), seed=SEED + 1)[0],
            wa[1],
        )
        for k in ["gain", "grand_mean", "speech_blind", "base_blind", "paired_blind"]:
            va, vb = as_panel(a, a[k]), as_panel(b, b[k])
            lo, hi = interval(boot_mean(va, wa) - boot_mean(vb, wb))
            data.append(
                dict(
                    split=name,
                    model=k,
                    main=va.mean(),
                    control=vb.mean(),
                    gap=va.mean() - vb.mean(),
                    low=lo,
                    high=hi,
                )
            )
    table = pd.DataFrame(data)
    table.to_csv(folder / "blind_protocol_gaps.csv", index=False)
    return table


def figures(results, df, qc, folder):
    table = results.query("group=='main' and split=='cross'").set_index("model")
    fig, ax = plt.subplots(2, 2, figsize=(12.8, 8.6), layout="constrained")

    def chart(axis, keys, title, labels):
        vals = table.loc[keys]
        ids = np.arange(len(keys))
        axis.plot(ids, vals.mae, "o-", lw=1.8, color="#145894")
        axis.vlines(ids, vals.mae_low, vals.mae_high, color="#145894", lw=1.3)
        axis.axhline(table.loc["protocol_median", "mae"], ls="--", c="#cc622a", lw=1.0)
        axis.set_xticks(ids, labels, rotation=25 if len(keys) > 6 else 0)
        axis.set(title=title, ylabel="Mean absolute error (points)")

    keys = [k for k in table.index if k.startswith("layer_")]
    chart(ax[0, 0], keys, "A    Layer probes", list(range(1, len(keys) + 1)))
    chart(ax[0, 1], [k + "_delta" for k in SIZES], "B    Encoder size", list(SIZES))
    chart(
        ax[1, 0],
        [
            "speech",
            "trf_delta",
            "cnn",
            "transformer",
            "omni_delta",
            "base_delta",
            "paired_control",
        ],
        "C    Matched gain prediction",
        ["Audio", "TRF", "CNN", "Transformer", "Omni", "Base", "Proposed"],
    )
    a = (
        df.query("group=='main' and split=='cross'")
        .groupby("subject")[["gain", "paired_control"]]
        .mean()
    )
    ax[1, 1].scatter(a.gain, a.paired_control, color="#047565")
    ax[1, 1].axline((0, 0), slope=1, color="0.6", ls="--")
    ax[1, 1].set(
        title="D    Mean gain per held-out listener",
        xlabel="Observed",
        ylabel="Predicted",
    )
    fig.suptitle(
        "Unseen listeners and passages    /    Main group",
        x=0.03,
        ha="left",
        fontsize=16,
    )
    fig.supxlabel(
        "Bars show crossed 95% intervals. Orange lines mark the training median."
    )
    fig.savefig(folder / "model_results.pdf")
    fig.savefig(folder / "model_results.png", dpi=200)
    plt.close(fig)
    if qc is not None:
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
        for axis, k, label in zip(
            axs,
            ["rms_SI", "n_bad", "clip_fraction"],
            ["Median sensor SD (SI)", "Bad sensor count", "Clipped fraction"],
        ):
            v = qc.pivot(index="subject", columns="passage", values="second_" + k)
            im = axis.imshow(v, aspect="auto", cmap="viridis", interpolation="nearest")
            axis.set(title=label, xlabel="Passage index", ylabel="Listener index")
            fig.colorbar(im, ax=axis)
        fig.savefig(folder / "quality_control.png", dpi=180)
        plt.close(fig)


def analyze(df, folder, qc=None):
    m = summarize(df, folder)
    t = compare(df, folder)
    g = group_gap(df, folder)
    figures(m, df, qc, folder)

    def val(k, split="cross", key="mae"):
        return m[(m.group == "main") & (m.model == k) & (m.split == split)].iloc[0][key]

    def contrast(k, ref):
        v = t[(t.test == k) & (t.reference == ref)].iloc[0]
        return f"{k} versus {ref} gave an MAE reduction of {v.mae_reduction:+.3f} points (crossed 95% interval {v.low:+.3f} to {v.high:+.3f}, family Holm p = {v.holm_within_family:.4g})."

    def gap(k):
        return g[(g.split == "cross") & (g.model == k)].gap.iloc[0]

    layers = m[
        (m.group == "main") & (m.split == "cross") & m.model.str.startswith("layer_")
    ].sort_values("mae")
    sizes = [val(s + "_delta") for s in SIZES]
    lines = [
        "# MEG evaluation",
        "",
        "Lower mean absolute error (MAE) is better. The primary endpoint is gain in the main group on unseen listeners AND passages.",
        "",
        "## Proposed estimator",
        contrast("paired_control", "base_delta"),
        contrast("paired_control", "protocol_median"),
        contrast("paired_control", "no_control"),
        contrast("paired_plus_first", "first_rating"),
        "",
        "## RQ1. Can neural features predict clarity?",
        contrast("base_delta", "protocol_mean"),
        contrast("base_delta", "random_delta"),
        contrast("rating_first", "rating_null_first"),
        contrast("rating_second", "rating_null_second"),
        f"The proposed model has a correlation of {val('paired_control', key='centered_r'):.3f} after removing listener and passage means for scoring.",
        "",
        "## RQ2. Where does the information appear?",
        f"The lowest observed Base layer MAE was {layers.iloc[0].mae:.3f} at {layers.iloc[0].model}. The validation-selected layer policy achieved {val('selected_layer'):.3f}. Selection on the outer table is descriptive. See the layers family for corrected contrasts.",
        "",
        "## RQ3. Does the model recover the difference between study groups?",
        f"Observed gain differed by {gap('gain'):+.3f}. When group was withheld at inference, the proposed model predicted a difference of {gap('paired_blind'):+.3f} and the Base probe predicted {gap('base_blind'):+.3f}.",
        "This comparison is vulnerable to recording cohort, timing and order differences. It cannot isolate the causal effect of priming.",
        "",
        "## RQ4. How well does the method transfer?",
        f"Proposed MAE was {val('paired_control', 'listener'):.3f} for held-out listeners, {val('paired_control', 'passage'):.3f} for held-out passages and {val('paired_control'):.3f} for both.",
        "",
        "## RQ5. Does a larger encoder help?",
        "XTiny, Tiny, Small and Base MAE values were "
        + ", ".join(f"{v:.3f}" for v in sizes)
        + ".",
        contrast("base_delta", "xtiny_delta"),
        "",
        "## Interpretation limits",
        "Sign flips and crossed bootstrap intervals condition on fitted predictions. Training sets overlap. Treat model p-values as exploratory and inspect holm_all. A negative reduction favors the reference. Review QC, ablations, the shifted-label sanity check, missing head frames and pretraining overlap before making claims.",
    ]
    (folder / "ANSWERS.md").write_text("\n\n".join(lines) + "\n")
    t.round(5).to_latex(
        folder / "contrasts.tex", index=False, float_format="%.4g", escape=True
    )
    m.query("split=='cross' and group=='main'")[
        ["model", "target", "mae", "mae_low", "mae_high", "rmse", "centered_r"]
    ].to_latex(folder / "scores.tex", index=False, float_format="%.3f", escape=True)
