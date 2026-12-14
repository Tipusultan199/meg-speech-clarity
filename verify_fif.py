"""Optional full sensor-interface exercise on one artificial trial. No performance claims."""

import argparse
import tempfile
from pathlib import Path

import mne
import numpy as np

from encoders import load_models
from meg import CODES, detect, process
from study import SEED, check, write_json


def run(weights, out):
    rng = np.random.default_rng(SEED)
    n = 157
    info = mne.create_info(
        [f"MEG{i:03}" for i in range(n)] + ["STI 014"], 1000, ["mag"] * n + ["stim"]
    )
    raw = rng.normal(scale=2e-13, size=(n + 1, 55000))
    raw[-1] = 0
    for j, c in enumerate(CODES["main"]):
        raw[-1, 100 + j * 18000 : 120 + j * 18000] = c
    for j, ch in enumerate(info["chs"][:n]):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        u = np.cross(v, [0, 0, 1])
        u /= np.linalg.norm(u)
        ch["loc"][:] = np.r_[0.1 * v, u, np.cross(v, u), v]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "voc-raw.fif"
        mne.io.RawArray(raw, info, first_samp=423, verbose=False).save(
            path, verbose=False
        )
        del raw
        with mne.io.read_raw_fif(path, verbose=False) as f:
            channel, pairs = detect(f, "main", 1)
            check(pairs.tolist() == [[100, 36100]], "FIF offsets failed")
            models = load_models(weights.resolve(), "cpu")
            vals = process(f, pairs, models, "cpu", rng.normal(size=(1, 2, 800)))
        check(
            vals["base"].shape == (1, 2, 12, 768)
            and vals["raw50"].shape == (1, 2, n, 800),
            "features failed",
        )
        write_json(
            out,
            dict(
                test="Artificial MNE FIF + simulated audio, no human performance data",
                detected_channel=channel,
                shapes={k: list(v.shape) for k, v in vals.items()},
            ),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    run(**vars(ap.parse_args()))
