import json

import mne
import numpy as np
import pandas as pd
import pytest

from learn import cross_residual, kernel_run, linear, normalized, proposed, protect
from meg import CODES, detect, event_pairs, preprocess, trf
from study import (
    INPUT,
    SIZES,
    boot_mean,
    boot_weights,
    digest,
    folds,
    holm,
    ratings,
    sign_test,
)


def toy():
    rng = np.random.default_rng(104)
    f = pd.DataFrame(
        [
            ("P" + str(i).zfill(2), "control" if i < 8 else "main", j + 1)
            for i in range(16)
            for j in range(8)
        ],
        columns=["subject", "group", "passage"],
    )
    f["first"] = rng.integers(0, 4, len(f))
    f["second"] = (f["first"] + rng.integers(-1, 3, len(f)) + (f.group == "main")).clip(
        0, 5
    )
    f["gain"] = f.second - f["first"]
    f["in_peaks"] = 1
    x = {
        k: rng.normal(size=(len(f), 2, 6)).astype("float32")
        for k in ["power", "trf", "qc"]
    }
    for name in (*SIZES, "omni", "random"):
        x[name] = rng.normal(size=(len(f), 2, 3 if name != "omni" else 1, 8)).astype(
            "float32"
        )
    x["base"][:, 1, 0, 0] += f.gain.to_numpy() * 2
    x["raw50"] = rng.normal(size=(len(f), 2, 4, 800)).astype("float32")
    return f, x


def test_real_inputs():
    f = ratings()
    for name, h in json.loads((INPUT / "audit.json").read_text())["digests"].items():
        assert digest(INPUT / name) == h
    assert f.shape == (1332, 7) and f.gain.between(-5, 5).all()
    assert len(ratings(True)) == 1404
    all_rows = ratings(True)
    omitted = all_rows.loc[~all_rows.subject.isin(f.subject)]
    assert len(omitted) == 72 and omitted.subject.nunique() == 2
    assert set(omitted.group) == {"main"} and (omitted.in_peaks == 0).all()
    z = np.load(INPUT / "speech.npz")
    assert z["acoustics"].shape == (36, 24) and z["envelopes"].shape == (36, 2, 800)
    assert np.array_equal(z["passages"], np.arange(1, 37))
    assert np.isclose(f[f.group == "main"].gain.mean(), 1.8055555556)
    assert np.isclose(f[f.group == "control"].gain.mean(), 0.523148148)
    assert pd.read_csv(INPUT / "peaks.csv").shape == (888, 7)


@pytest.mark.parametrize("kind,count", [("cross", 20), ("listener", 5), ("passage", 4)])
def test_coverage(kind, count):
    f = ratings()
    pairs = list(folds(f, kind))
    assert len(pairs) == count and sorted(
        np.concatenate([v for _, _, v in pairs])
    ) == list(range(len(f)))
    for _, tr, te in pairs:
        if kind != "passage":
            assert set(f.subject[tr]).isdisjoint(f.subject[te])
        if kind != "listener":
            assert set(f.passage[tr]).isdisjoint(f.passage[te])


def test_sign_and_holm():
    assert np.allclose(holm([0.032, 0.01, 0.7]), [0.064, 0.03, 0.7])
    assert sign_test(np.zeros(7)) == 1
    assert np.isclose(boot_mean(np.ones((4, 8)), boot_weights(4, 8, 10)).mean(), 1)


def test_event_protocol():
    for g, codes in CODES.items():
        e = np.c_[500 + np.arange(108) * 20000, np.zeros(108), np.tile(codes, 36)]
        got = event_pairs(e, g, 1000, 2160000, 500)
        assert got[0].tolist() == [0, 40000 if g == "main" else 20000]
        with pytest.raises(ValueError):
            event_pairs(e[:-1], g, 1000, 2160000, 500)
        with pytest.raises(ValueError):
            event_pairs(e, "main" if g == "control" else "control", 1000, 2160000, 500)
        e[1, 0] = 500
        with pytest.raises(ValueError):
            event_pairs(e, g, 1000, 2160000, 500)


def test_fif(tmp_path):
    a = np.zeros((2, 55000))
    for i, c in enumerate(CODES["control"]):
        a[-1, 100 + i * 18000 : 110 + i * 18000] = c
    raw = mne.io.RawArray(
        a,
        mne.create_info(["MEG001", "STI 014"], 1000, ["mag", "stim"]),
        first_samp=452,
        verbose=False,
    )
    fn = tmp_path / "voc-raw.fif"
    raw.save(fn, verbose=False)
    with mne.io.read_raw_fif(fn, verbose=False) as rec:
        _, pairs = detect(rec, "control", count=1)
        assert pairs.tolist() == [[100, 18100]]
        with pytest.raises(ValueError):
            detect(rec, "main", count=1)


def test_bandpass_axes_and_shapes():
    t = np.arange(17000) / 1000
    x = 1.0e-13 * np.sin(2 * np.pi * np.arange(6, 16)[:, None] * t)
    z, o, r, p, q = preprocess(x, 1000, [False] * 10)
    assert z.shape == (10, 3200) and o.shape == (10, 4096) and r.shape == (10, 800)
    assert np.allclose(
        np.argmax(abs(np.fft.rfft(z, axis=1)), axis=1) / 16, np.arange(6, 16)
    )
    assert trf(r, np.random.default_rng(0).normal(size=(2, 800))).shape == (520,)
    with pytest.raises(ValueError):
        preprocess(x.T, 1000, [False] * 10)
    with pytest.raises(ValueError):
        preprocess(x, 200, [False] * 10)
    x2 = x.copy()
    x2[3] *= 1.0e3
    np.testing.assert_allclose(preprocess(x2, 1000, [False] * 10)[0][4], z[4])


def test_residual_and_psd():
    f, x = toy()
    _, tr, te = next(folds(f, ns=2, npas=2))
    g = f.iloc[tr]
    y = g.gain.to_numpy()
    r = cross_residual(g, y)
    for cols in [["subject"], ["group", "passage"]]:
        assert np.max(abs(g.assign(r=r).groupby(cols).r.mean())) < 1.0e-8
    k, w = proposed(x["base"][np.r_[tr, te]], g, y)
    assert np.isclose(w.sum(), 1)
    for a in k.values():
        assert np.linalg.eigvalsh(a).min() > -1.0e-7
        assert abs(a[: len(tr)].mean()) < 1.0e-7


def test_dual_primal_equivalence():
    f, x = toy()
    n = len(f)
    z = x["trf"][:, 0].astype(float)
    y = f.gain.to_numpy(float)
    c = np.where(f.group.values == "control")[0]
    d = np.c_[np.ones(len(c)), y[c]]
    h = np.eye(len(c)) - d @ np.linalg.pinv(d)
    primal = z @ np.linalg.inv(np.eye(z.shape[1]) + z[c].T @ h @ z[c]) @ z.T
    np.testing.assert_allclose(
        protect(z @ z.T, f, y), normalized(primal, n), atol=1.0e-8
    )


def test_no_test_outcome_leakage():
    f, x = toy()
    _, tr, te = next(folds(f, ns=2, npas=2))
    z = f.copy()
    z.loc[te, "second"] = 5
    z.loc[te, "gain"] = 5 - z.loc[te, "first"]
    a, w = kernel_run(f, x, tr, te)
    b, v = kernel_run(z, x, tr, te)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
    np.testing.assert_allclose(w, v)
    # One test row cannot change another test row's prediction via normalization.
    x["base"][te[0]] *= 100
    c, _ = kernel_run(f, x, tr, te)
    np.testing.assert_allclose(
        a["paired_control"][:, 1:], c["paired_control"][:, 1:], atol=1e-8
    )
    # Group-blind inference must not read held-out group identity.
    z.loc[te, "group"] = "control"
    d, _ = kernel_run(z, x, tr, te)
    np.testing.assert_allclose(d["paired_blind"], c["paired_blind"])


def test_full_analysis_with_simulated_arrays(tmp_path):
    from evaluate import analyze, run_folds

    f, x = toy()
    df = run_folds(f, x, tmp_path, "cpu", small=True)
    assert len(df) == 3 * len(f)
    cached = run_folds(f, x, tmp_path, "cpu", small=True)
    pd.testing.assert_frame_equal(
        df, cached, check_dtype=False, check_exact=False, atol=1e-7
    )
    analyze(df, tmp_path)
    checks = pd.read_csv(tmp_path / "contrasts.csv")
    assert checks.holm_all.between(0, 1).all()
    assert (tmp_path / "ANSWERS.md").exists() and (
        tmp_path / "model_results.pdf"
    ).stat().st_size > 0


def test_feature_transform_never_reads_test_ratings():
    f, x = toy()
    _, tr, te = next(folds(f, ns=2, npas=2))
    mod = f.copy()
    mod.loc[te, "first"] = 2
    mod.loc[te, "gain"] = mod.loc[te, "second"] - 2
    a, _ = kernel_run(f, x, tr, te)
    b, _ = kernel_run(mod, x, tr, te)
    for k in set(a) - {"paired_plus_first"}:
        np.testing.assert_allclose(a[k], b[k])


def test_negative_order_and_positive_control():
    # If the subject effect and passage effect add exactly, no interaction remains.
    f, x = toy()
    y = f.passage.to_numpy() + pd.factorize(f.subject)[0]
    assert abs(cross_residual(f, y)).max() < 1.0e-10
    a = linear(x["base"][:, 1, 0] - x["base"][:, 0, 0], 64)
    assert np.isclose(np.trace(a[:64, :64]) / 64, 1.0)
