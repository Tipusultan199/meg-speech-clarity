"""Rebuild local numeric inputs from the three small Dryad archives."""

import ast
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy import signal
from scipy.io.wavfile import read

from study import INPUT, check, digest, ratings, save_npz, write_json


def audio_features(x, fs):
    check(
        x.ndim == 1 and fs == 44100 and x.dtype == np.int16,
        "Expected mono 44100 Hz PCM16",
    )
    y = x[fs : 17 * fs].astype(float) / 32768
    check(len(y) == 16 * fs and np.std(y) > 0, "short or silent passage")
    env = np.sqrt(np.mean(y.reshape(800, -1) ** 2, axis=1))
    on = np.maximum(0, np.diff(env, prepend=env[0]))
    f, p = signal.welch(y, fs=fs, nperseg=2048)
    bands = np.geomspace(50, 4000, 17)
    spec = [
        np.log10(p[(f >= a) & (f < b)].sum() + 1.0e-18)
        for a, b in zip(bands, bands[1:])
    ]
    f2, p2 = signal.welch(env, fs=50, nperseg=200)
    mods = [
        np.log10(p2[(f2 >= a) & (f2 < b)].sum() + 1.0e-18)
        for a, b in ((0.5, 2), (2, 4), (4, 8), (8, 16))
    ]
    return np.array(
        spec + mods + [env.mean(), env.std(), on.mean(), on.std()]
    ), np.array([env, on])


def prepare(folder):
    meta = json.loads((INPUT / "dryad.json").read_text())
    for key in ("behavioral.zip", "Codes.zip", "stimuli.zip"):
        check(
            digest(folder / key) == meta[key]["sha256"],
            f"Dryad checksum failed for {key}",
        )
    with zipfile.ZipFile(folder / "Codes.zip") as z:
        s = "\n".join(
            "".join(c["source"])
            for c in json.loads(z.read("Codes/results1.ipynb"))["cells"]
        )
        exp = z.read("Codes/exp.py").decode()
        check(
            all(
                x in exp
                for x in (
                    "164: 'pre'",
                    "165: 'clean'",
                    "166: 'post'",
                    "str(post_count)+'_vocodedp'",
                    "str(pre_count)+'_vocoded'",
                )
            ),
            "changed event convention",
        )
    rows = []
    peaks = []
    audit = {}
    with zipfile.ZipFile(folder / "behavioral.zip") as z:
        for group, header, var in [
            ("main", ["Trial", "PRE", "Q2", "POST"], "subject_gp"),
            ("control", ["Trial", "PRE1", "Q2", "PRE2"], "control_gp"),
        ]:
            w = openpyxl.load_workbook(
                io.BytesIO(z.read(f"behavioral/Ratings_{group}.xlsx")),
                data_only=True,
                read_only=True,
            )
            peak = pd.read_csv(
                z.open(
                    "behavioral/envonp1wr"
                    + ("control" if group == "control" else "")
                    + "_final.csv"
                )
            )
            ids = set(peak.subject)
            listed = [
                set(ast.literal_eval(x))
                for x in re.findall(var + r"\s*=\s*(\[[^\]]*\])", s)
            ]
            check(
                ids in listed and ids <= set(w.sheetnames),
                "Peak table and notebook disagree",
            )
            check(
                len(peak) == 24 * len(ids)
                and not peak.duplicated(
                    ["subject", "feature", "hemi", "condition"]
                ).any(),
                "duplicate TRF",
            )
            check(
                set(peak.condition) == {"PRE", "POST", "CLEAN"}
                and set(peak.hemi) == {"lh", "rh"}
                and set(peak.feature) == {"env", "on", "pho", "wor"},
                "unexpected peak labels",
            )
            check(np.isfinite(peak[["P1", "N1"]]).all().all(), "nonfinite peak")
            peaks.append(
                peak[["subject", "feature", "condition", "hemi", "P1", "N1"]].assign(
                    group=group
                )
            )
            audit[group] = dict(
                sheets=len(w.sheetnames),
                matched=len(ids),
                extras=sorted(set(w.sheetnames) - ids),
                peak_rows=len(peak),
            )
            for sh in w:
                cells = list(sh.values)
                check(list(cells[0][:4]) == header, "ratings columns")
                for i, row in enumerate(cells[1:37], 1):
                    tr, a, _, b = row[:4]
                    check(
                        tr == i and a in range(6) and b in range(6),
                        f"invalid trial or rating {sh.title} {i}",
                    )
                    rows.append(
                        [
                            sh.title,
                            group,
                            int(tr),
                            int(a),
                            int(b),
                            int(b - a),
                            int(sh.title in ids),
                        ]
                    )
    pd.DataFrame(
        rows,
        columns=["subject", "group", "passage", "first", "second", "gain", "in_peaks"],
    ).to_csv(INPUT / "paired.csv", index=False)
    pd.concat(peaks).to_csv(INPUT / "peaks.csv", index=False)
    xf = []
    stim = []
    files = []
    with zipfile.ZipFile(folder / "stimuli.zip") as z:
        for i in range(1, 49):
            pair = []
            for k in ("", "_vocoded"):
                name = f"stimuli/split{i}{k}.wav"
                fs, a = read(io.BytesIO(z.read(name)))
                pair.append((fs, len(a)))
                x, v = audio_features(a, fs)
                files.append(
                    [
                        name,
                        i,
                        len(a) / fs,
                        fs,
                        i <= 36 and bool(k),
                        float(
                            np.sqrt(
                                (a.astype(float) / 32768 @ (a.astype(float) / 32768))
                                / len(a)
                            )
                        ),
                    ]
                )
            check(pair[0] == pair[1], f"audio length mismatch {i}")
            if i <= 36:
                xf.append(x)
                stim.append(v)
    audio = pd.DataFrame(
        files, columns=["file", "passage", "seconds", "hz", "used", "rms"]
    )
    audio.to_csv(INPUT / "wav_inventory.csv", index=False)
    save_npz(
        INPUT / "speech.npz",
        acoustics=np.stack(xf),
        envelopes=np.stack(stim),
        passages=np.arange(1, 37),
    )
    audit["audio"] = dict(
        files=len(files),
        used=len(xf),
        seconds_min=audio.query("used").seconds.min(),
        seconds_max=audio.query("used").seconds.max(),
        mapping="Ordinal by event type as in exp.py. One degraded file per passage. No independent playback log.",
    )
    audit["primary_pairs"] = len(ratings())
    audit["sensitivity_pairs"] = len(ratings(True))
    audit["digests"] = {
        f: digest(INPUT / f)
        for f in ("paired.csv", "peaks.csv", "speech.npz", "wav_inventory.csv")
    }
    write_json(INPUT / "audit.json", audit)
    print(audit)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
