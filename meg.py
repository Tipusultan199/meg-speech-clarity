"""Read one listener at a time. Every temporal operation is local to one degraded presentation."""

import argparse
import json
import os
import re
import time
from pathlib import Path

import mne
import numpy as np
from scipy import linalg, signal

from folders import catalog, current, fingerprint
from study import INPUT, SEED, check, digest, ratings, save_npz, write_json

CODES = {"main": (164, 165, 166), "control": (164, 166, 165)}


def event_pairs(events, group, sfreq, n_times, first=0, count=36):
    x = np.asarray(events, dtype=int)
    x = x[np.isin(x[:, 2], [164, 165, 166])]
    check(
        len(x) == count * 3 and np.array_equal(x[:, 2], np.tile(CODES[group], count)),
        f"{group} expected {count} ordered triplets {CODES[group]}, found {len(x)} events, first codes {x[:9, 2].tolist()}",
    )
    onset = x[:, 0] - first
    check(
        onset[0] >= 0 and np.min(np.diff(np.r_[onset, n_times])) >= 17 * sfreq,
        "invalid or overlapping 17 s epochs",
    )
    return np.c_[onset[x[:, 2] == 164], onset[x[:, 2] == 166]]


def detect(raw, group, count=36):
    fs = raw.info["sfreq"]
    names = [
        raw.ch_names[j]
        for j in mne.pick_types(raw.info, meg=False, stim=True, exclude=[])
    ]
    candidates = []
    summary = {}

    def add(key, a):
        if len(a) == 0:
            return
        try:
            pairs = event_pairs(a, group, fs, raw.n_times, raw.first_samp, count)
        except ValueError as e:
            summary[key] = str(e)
            return
        candidates.append((key, pairs))

    for n in names:
        a = mne.find_events(
            raw,
            stim_channel=n,
            consecutive=True,
            initial_event=True,
            shortest_event=1,
            uint_cast=True,
            verbose="ERROR",
        )
        add(n, a)
    if len(raw.annotations):
        a, _ = (
            mne.events_from_annotations(
                raw,
                event_id=lambda s: int(s) if s in ["164", "165", "166"] else None,
                regexp=None,
                verbose="ERROR",
            )
            if any(x in ("164", "165", "166") for x in raw.annotations.description)
            else ([], {})
        )
        add("numeric annotation", a)
    if not candidates and len(names) == 8:
        # KIT digital lines, synthesize only when exact trigger values are recovered.
        vals = raw.get_data(picks=names)
        if np.all(np.isin(np.unique(vals), [0, 1])):
            for order in [1, -1]:
                y = (2 ** np.arange(8)) @ vals[::order].astype("int32")
                k = np.flatnonzero(np.diff(y, prepend=0) != 0)
                add("8-bit " + str(order), np.c_[k + raw.first_samp, 0 * k, y[k]])
    check(bool(candidates), f"No verified event stream. {names} {summary}")
    check(
        all(np.array_equal(candidates[0][1], x[1]) for x in candidates),
        "Conflicting event streams",
    )
    return candidates[0]


def geometry(raw, picks):
    from mne.transforms import apply_trans
    from neuralset.extractors.channels import fsaverage_head_to_mni

    ts = raw.get_channel_types(picks=picks)
    loc = np.stack([raw.info["chs"][i]["loc"] for i in picks])
    grad = np.array(ts) == "grad"
    xyz = loc[:, :3]
    vec = np.where(grad[:, None], loc[:, 3:6], loc[:, 9:12])
    check(
        np.isfinite(np.c_[xyz, vec]).all()
        and np.max(abs(xyz)) < 1
        and np.min(np.linalg.norm(vec, axis=1)) > 0.5,
        "bad geometry or units",
    )
    scanner = np.c_[xyz, vec, ~grad, grad]
    mni = scanner.copy()
    trans = raw.info["dev_head_t"]
    if trans is not None:
        t = fsaverage_head_to_mni() @ trans["trans"]
        mni[:, :3] = apply_trans(t, xyz)
        mni[:, 3:6] = apply_trans(t, vec, move=False)
    else:
        mni[:, :6] = 0.0
    return mni.astype("float32"), scanner.astype("float32")


def filt(a, fs, fr, band):
    sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, a, axis=-1)
    for freq in [50, 60]:
        b, c = signal.iirnotch(freq, 30, fs)
        y = signal.filtfilt(b, c, y, axis=-1)
    return signal.resample_poly(y, fr, fs, axis=-1, padtype="line")[:, fr : 17 * fr]


def robust(a):
    q1, m, q3 = np.quantile(a, [0.25, 0.5, 0.75], axis=1, keepdims=True)
    return ((a - m) / np.maximum(q3 - q1, 1.0e-25)).clip(-20, 20)


def preprocess(raw_epoch, fs, bad):
    """Epoch starts at trigger. Inputs are in native SI units (sensors, 17*fs)."""
    check(
        fs == 1000 and raw_epoch.ndim == 2 and raw_epoch.shape[1] == fs * 17,
        "samples or axes incorrect",
    )
    check(np.isfinite(raw_epoch).all(), "NaN/Inf MEG")
    bad = np.asarray(bad, bool) | (np.ptp(raw_epoch, axis=1) < 1.0e-22)
    check(bad.mean() <= 0.10, ">10% bad sensors")
    x = raw_epoch.copy()
    x[bad] = 0
    y = filt(x, fs, 200, [0.1, 75])
    omni = filt(x, fs, 256, [0.1, 96])
    check(y.shape == (len(x), 3200) and omni.shape == (len(x), 4096), "resample axes")
    z = robust(y)
    # Channel AND time indices kept. No trials contribute to other trials' filters.
    low = signal.resample_poly(y, 1, 4, axis=1)
    f, p = signal.welch(y, fs=200, nperseg=400, axis=-1)
    power = np.stack(
        [
            np.log10(p[:, (f >= a) & (f < b)].mean(1) + 1.0e-38)
            for a, b in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (45, 75)]
        ],
        axis=-1,
    )
    qc = np.array(
        [
            np.median(np.std(y[~bad], axis=1)),
            np.max(np.abs(y)),
            bad.sum(),
            np.mean(abs(z) >= 20),
            np.median(np.ptp(x[~bad], axis=1)),
        ]
    )
    check(qc[0] > 1.0e-22 and np.isfinite(qc).all(), "flat channels after filtering")
    return z, omni, robust(low), power.flatten(), qc


def trf(low, env):
    """Sensor-space, 2 features x 26 nonnegative lags. The first 25 samples are dropped."""
    check(
        env.shape == (2, 800) and low.shape[1] == 800,
        "require 50 Hz aligned audio and MEG",
    )
    a = signal.sosfiltfilt(
        signal.butter(3, [1, 10], btype="bandpass", fs=50, output="sos"), low, axis=1
    )
    e = (env - env.mean(1, keepdims=True)) / np.maximum(
        env.std(1, keepdims=True), 1e-12
    )
    design = (
        np.lib.stride_tricks.sliding_window_view(e, 26, axis=1)[:, :, ::-1]
        .transpose(1, 0, 2)
        .reshape(775, 52)
    )
    w = linalg.solve(
        design.T @ design + 100 * np.eye(52), design.T @ a[:, 25:].T, assume_a="pos"
    )
    return w.flatten()


def read_listener(files, data, group, count=36):
    """Open with the original directory structure intact so MNE can follow linked files."""
    items = [current(data, f).resolve() for f in files]
    hits = []
    errors = []
    for path in sorted(items):
        if re.search(r"-[1-9][0-9]*\.fiff?(\.gz)?$", path.name) and any(
            path.with_name(re.sub(r"-\d+\.fif", r".fif", path.name)) == x for x in items
        ):
            continue
        if re.search(r"_split-(?!0*1_)\d+_", path.name):
            continue
        raw = None
        try:
            raw = mne.io.read_raw_fif(
                path, preload=False, on_split_missing="raise", verbose="ERROR"
            )
            check(
                np.isclose(raw.info["sfreq"], 1000, atol=1.0e-5, rtol=0),
                "expected 1000 Hz",
            )
            check(
                {Path(x).resolve() for x in raw.filenames} <= set(items),
                "Linked FIF points to a file outside this participant inventory",
            )
            chan, onsets = detect(raw, group, count)
            hits.append((raw, chan, onsets))
        except (OSError, RuntimeError, ValueError, TypeError) as e:
            if raw is not None:
                raw.close()
            errors.append(f"{path.name} {e}")
    if len(hits) != 1:
        for item in hits:
            item[0].close()
    check(
        len(hits) == 1,
        f"Expected one unambiguous continuous task file, found {len(hits)}. {errors}",
    )
    return hits[0]


def process(raw, pairs, models, device, env):
    from encoders import embed

    picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])
    check(
        len(picks) == 157, "Expected 157 KIT head sensors excluding reference channels"
    )
    bad = [raw.ch_names[i] in raw.info["bads"] for i in picks]
    mni, scanner = geometry(raw, picks)
    arrays = {}
    for idx, start in enumerate(pairs.ravel()):
        a = raw.get_data(
            picks=picks,
            start=int(start),
            stop=int(start) + 17000,
            reject_by_annotation="NaN",
        )
        z, o, x, power, qc = preprocess(a, 1000, bad)
        t = trf(x, env[idx // 2])
        obj = embed(models, z, o, mni, scanner, device)
        obj.update(power=power, raw50=x, trf=t, qc=qc)
        for name, y in obj.items():
            check(np.isfinite(y).all(), name)
            arrays.setdefault(name, []).append(np.asarray(y, dtype=np.float32))
    result = {
        name: np.stack(v).reshape(len(pairs), 2, *v[0].shape)
        for name, v in arrays.items()
    }
    return dict(
        **result,
        mni=mni,
        scanner=scanner,
        onsets=pairs,
        channels=np.array([raw.ch_names[i] for i in picks]),
    )


def assigned(cohort, rank):
    if rank is None:
        return list(sorted(cohort))
    check(rank in (0, 1), "bad worker index")
    return sorted(
        pid
        for g in sorted(set(cohort.values()))
        for pid in sorted(k for k, v in cohort.items() if v == g)[rank::2]
    )


def preflight(data, cohort, table, dest, count=36, rank=None):
    """Check every task before running any trained encoder on the human data."""
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / ("folder_audit.json" if rank is None else f"audit_{rank}.json")
    identity = fingerprint(table)
    if os.getenv("INVENTORY_ID"):
        check(
            identity == os.environ["INVENTORY_ID"],
            "Folder contents changed after submission",
        )
    canonical = None
    reports = {}
    for pid in assigned(cohort, rank):
        group = cohort[pid]
        print("Checking uploaded recording", pid, flush=True)
        try:
            raw, chan, pairs = read_listener(table[pid], data, group, count)
            try:
                picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])
                check(
                    len(picks) == 157, f"Expected 157 primary sensors, got {len(picks)}"
                )
                names = [raw.ch_names[j] for j in picks]
                if canonical is None:
                    canonical = names
                check(names == canonical, "Channel order differs across participants")
                geometry(raw, picks)
                # Read the last requested sample of the final degraded presentation.
                edge = int(pairs.max()) + 17000
                sample = raw.get_data(picks=picks, start=edge - 1, stop=edge)
                check(
                    sample.shape == (157, 1) and np.isfinite(sample).all(),
                    "Final degraded epoch missing or unreadable",
                )
                used = {Path(x).resolve() for x in raw.filenames}
                paths = {str(current(data, f).resolve()): f["path"] for f in table[pid]}
                pieces = {paths[str(x)]: digest(x) for x in sorted(used)}
                for record in table[pid]:
                    current(data, record)
                reports[pid] = dict(
                    group=group,
                    channels=names,
                    onsets=pairs.tolist(),
                    stream=chan,
                    first_samp=int(raw.first_samp),
                    samples=int(raw.n_times),
                    hz=float(raw.info["sfreq"]),
                    n_meg=len(picks),
                    pairs=int(len(pairs)),
                    head_transform=raw.info["dev_head_t"] is not None,
                    sha256=pieces,
                    first_path=paths[str(Path(raw.filenames[0]).resolve())],
                )
            finally:
                raw.close()
        except Exception as exc:
            raise ValueError(f"Cannot validate {pid} ({group}): {exc}") from exc
    record = dict(
        inventory=identity,
        recordings=reports,
        integrity="Local SHA-256 of uploaded files. Source ZIP hashes do not apply to extracted files.",
    )
    if receipt.exists():
        old = json.loads(receipt.read_text())
        check(
            old == record,
            "Recording contents changed since the previous job. Check the upload before reusing this run.",
        )
    write_json(receipt, record)
    print("Preflight passed for", len(reports), "listeners", flush=True)
    return record


def combine(dest, cohort, table, stage):
    """Only the coordinator publishes the complete, ordered manifest."""
    identity = fingerprint(table)
    recorded = {}
    canonical = None
    for r in (0, 1):
        z = json.loads((dest / f"audit_{r}.json").read_text())
        check(z["inventory"] == identity, "mismatched input version")
        obs = z["recordings"]
        check(
            sorted(obs) == assigned(cohort, r) and not set(recorded).intersection(obs),
            "invalid listener shard",
        )
        for pid, it in obs.items():
            if canonical is None:
                canonical = it["channels"]
            check(
                it["channels"] == canonical and len(canonical) == 157,
                "global channel order",
            )
            check(
                cohort[pid] == it["group"]
                and it["pairs"] == 36
                and len(it["onsets"]) == 36,
                "invalid recording metadata",
            )
        recorded.update(obs)
    check(set(recorded) == set(cohort), "missing listeners")
    if stage == "audit":
        write_json(dest / "inventory.json", table)
        write_json(
            dest / "folder_audit.json",
            dict(inventory=identity, recordings=recorded, integrity=z["integrity"]),
        )
        print("Validated recordings", len(recorded), flush=True)
        return
    from encoders import DIMS

    params = None
    expected = dict(**DIMS, raw50=(157, 800), qc=(5,), power=(942,), trf=(8164,))
    for r in (0, 1):
        receipt = json.loads((dest / f"features_{r}.json").read_text())
        check(
            receipt["subjects"] == assigned(cohort, r)
            and receipt["inventory"] == identity,
            "feature ownership mismatch",
        )
        if params is None:
            params = receipt["counts"]
        check(
            params == receipt["counts"] and set(params) == set(DIMS),
            "inconsistent encoders",
        )
        for pid in receipt["subjects"]:
            meta = json.loads((dest / f"{pid}.json").read_text())
            check(
                meta["subject"] == pid and meta["group"] == cohort[pid],
                "feature subject mismatch",
            )
            with np.load(dest / f"{pid}.npz", allow_pickle=False) as x:
                check(
                    np.array_equal(x["channels"], canonical)
                    and np.array_equal(x["onsets"], recorded[pid]["onsets"]),
                    "channel or time mismatch",
                )
                for k, dim in expected.items():
                    v = x[k]
                    check(
                        v.shape == (36, 2, *dim) and np.isfinite(v).all(),
                        f"{pid} {k} shape or finite check failed",
                    )
    write_json(dest / "parameter_counts.json", params)
    write_json(
        dest / "complete.json",
        dict(subjects=sorted(cohort), n_pairs=36 * len(cohort), inventory=identity),
    )
    print("All feature arrays checked", flush=True)


def extract(
    data, weights, dest, device="cuda", preflight_only=False, rank=None, merge=None
):
    import torch

    dest.mkdir(parents=True, exist_ok=True)
    f = ratings()
    cohort = f.groupby("subject").group.first().to_dict()
    table = catalog(data, cohort)
    if os.environ.get("INVENTORY_ID"):
        check(
            fingerprint(table) == os.environ["INVENTORY_ID"],
            "data changed since launch",
        )
    if merge:
        return combine(dest, cohort, table, merge)
    if rank is None:
        write_json(dest / "inventory.json", table)
    if preflight_only:
        preflight(data, cohort, table, dest, rank=rank)
        return
    receipt = dest / "folder_audit.json"
    if not receipt.is_file():
        check(rank is None, "waiting for complete recording audit")
        preflight(data, cohort, table, dest)
    audit = json.loads(receipt.read_text())
    check(
        audit["inventory"] == fingerprint(table)
        and set(audit["recordings"]) == set(cohort),
        "Preflight inventory mismatch",
    )
    from encoders import load_models

    env = np.load(INPUT / "speech.npz")["envelopes"]
    torch.manual_seed(SEED)
    models = load_models(weights.resolve(), device)
    counts = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    if rank is None:
        write_json(dest / "parameter_counts.json", counts)
    canonical = None
    for pid in assigned(cohort, rank):
        group = cohort[pid]
        start = time.monotonic()
        target = dest / f"{pid}.npz"
        if not target.exists():
            print("Reading", pid, flush=True)
            raw, chan, pairs = read_listener(table[pid], data, group)
            try:
                print(pid, chan, raw.info["sfreq"], pairs.shape, flush=True)
                start_path = data / audit["recordings"][pid]["first_path"]
                check(
                    Path(raw.filenames[0]).resolve() == start_path.resolve(),
                    "Task file differs from preflight",
                )
                vals = process(raw, pairs, models, device, env)
                for rec in table[pid]:
                    current(data, rec)
                write_json(
                    dest / f"{pid}.json",
                    dict(
                        subject=pid,
                        group=group,
                        source=Path(raw.filenames[0]).name,
                        triggers=chan,
                        first_samp=int(raw.first_samp),
                        dev_head=raw.info["dev_head_t"] is not None,
                        bad_sensors=raw.info["bads"],
                        seconds=round(time.monotonic() - start, 2),
                    ),
                )
                save_npz(target, **vals)
            finally:
                raw.close()
        with np.load(target, allow_pickle=False) as z:
            if canonical is None:
                canonical = z["channels"]
            check(
                np.array_equal(z["channels"], canonical),
                "MEG channels do not match across people",
            )
            print(
                pid,
                "[pairs, presentations, channels, time]",
                z["raw50"].shape,
                "[pairs, presentations, layers, width]",
                z["base"].shape,
                flush=True,
            )
    check(
        fingerprint(catalog(data, cohort)) == audit["inventory"],
        "Input folders changed during extraction",
    )
    if rank is None:
        write_json(dest / "complete.json", dict(subjects=list(cohort), n_pairs=len(f)))
    else:
        write_json(
            dest / f"features_{rank}.json",
            dict(
                subjects=assigned(cohort, rank),
                counts=counts,
                inventory=audit["inventory"],
            ),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("data", "weights", "dest"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preflight", dest="preflight_only", action="store_true")
    ap.add_argument("--rank", type=int, choices=[0, 1])
    ap.add_argument("--merge", choices=["audit", "features"])
    extract(**vars(ap.parse_args()))
