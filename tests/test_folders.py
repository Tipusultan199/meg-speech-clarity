"""Folder-layout and recording-boundary tests on isolated synthetic fixtures."""

import os
import subprocess
from pathlib import Path

import mne
import numpy as np
import pytest

from folders import catalog, current, fingerprint, participants
from meg import CODES, preflight, read_listener
from study import HERE, digest


def add(root, filename):
    out = root / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"layout-only test")
    return out


def test_catalog_excludes_empty_room(tmp_path):
    cohort = {"R9997": "main", "R9998": "main", "R9999": "control"}
    for folder, pid in zip(["meg_main1", "meg_main2", "meg_control"], cohort):
        for kind in ("emptyroom", "trans", "voc"):
            add(tmp_path, f"{folder}/{folder}/{pid}/{pid}_{kind}-raw.fif")
    add(tmp_path, "__MACOSX/R9998/._voc-raw.fif")
    add(tmp_path, "meg_control/R9999/._test.fif")
    table = catalog(tmp_path, cohort)
    assert all(len(f) == 1 and "voc-raw" in f[0]["path"] for f in table.values())
    with pytest.raises(ValueError, match="R2222"):
        catalog(tmp_path, {**cohort, "R2222": "main"})


def test_invalid_folders(tmp_path):
    cohort = {"R9997": "main"}
    wrong = add(tmp_path, "meg_control/R9997-voc-raw.fif")
    with pytest.raises(ValueError, match="protocol mismatch"):
        catalog(tmp_path, cohort)
    wrong.unlink()
    path = add(tmp_path, "meg_main1/R9997-voc-raw.fif")
    old = catalog(tmp_path, cohort)
    path.write_bytes(b"changed!")
    assert fingerprint(catalog(tmp_path, cohort)) != fingerprint(old)
    with pytest.raises(ValueError, match="changed"):
        current(tmp_path, old["R9997"][0])
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Empty file"):
        catalog(tmp_path, cohort)


def test_whole_cohort_quick_scan(tmp_path):
    for i, (pid, g) in enumerate(participants().items()):
        directory = "meg_control" if g == "control" else "meg_main" + str(1 + i % 2)
        path = add(tmp_path, f"Data folder/{directory}/{directory}/{pid}/voc-raw.fiff")
    env = dict(os.environ, PROJECT_ROOT=str(tmp_path), DATA_DIR=str(tmp_path))
    args = ["bash", str(HERE / "launch.sh"), "check"]
    r = subprocess.run(args, capture_output=True, text=True, env=env)
    assert (
        r.returncode == 0
        and "37 / 37" in r.stderr
        and "25 main, 12 control" in r.stderr
    )
    assert not (tmp_path / "weights").exists()
    path.unlink()
    r = subprocess.run(args[:-1], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and pid in r.stderr and not (tmp_path / "weights").exists()


def test_folder_mne_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv("INVENTORY_ID", raising=False)
    path = tmp_path / "meg_control" / "R9999" / "R9999_voc-raw.fif"
    path.parent.mkdir(parents=True)
    n = 157
    info = mne.create_info(
        [f"MEG{i:03d}" for i in range(n)] + ["STI 014"], 1000.0, ["mag"] * n + ["stim"]
    )
    arr = np.zeros((n + 1, 55000))
    for j, c in enumerate(CODES["control"]):
        arr[-1, 100 + j * 18000 : 120 + j * 18000] = c
    for j, ch in enumerate(info["chs"][:n]):
        v = np.array([np.cos(j), np.sin(j), 0.0])
        u = np.array([0.0, 0.0, 1.0])
        ch["loc"][:] = np.r_[v * 0.1, u, np.cross(v, u), v]
    mne.io.RawArray(arr, info, first_samp=413, verbose=False).save(path, verbose=False)
    del arr
    h = digest(path)
    f = {"R9999": "control"}
    table = catalog(tmp_path, f)
    raw, chan, pairs = read_listener(table["R9999"], tmp_path, "control", count=1)
    with raw:
        assert chan == "STI 014" and pairs.tolist() == [[100, 18100]]
        assert Path(raw.filenames[0]) == path and not raw.preload
    report = preflight(tmp_path, f, table, tmp_path / "runs" / "audit", count=1)
    assert report["recordings"]["R9999"]["sha256"][str(path.relative_to(tmp_path))] == h
    assert digest(path) == h
    with pytest.raises(ValueError, match="ordered triplets"):
        preflight(tmp_path, f, table, tmp_path / "runs" / "audit", count=36)
    with pytest.raises(ValueError, match="ordered triplets"):
        read_listener(table["R9999"], tmp_path, "main", count=1)
