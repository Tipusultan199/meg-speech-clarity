"""Verify expected outputs and archive only portable numeric results and provenance."""

import importlib.metadata
import json
import os
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from study import HERE, INPUT, check, digest, ratings, write_json


def finish(run):
    path = run / "analysis"
    expected = ratings()
    d = pd.read_csv(path / "predictions.csv")
    check(
        set(d.split) == {"cross", "listener", "passage"} and d.fold.nunique() == 29,
        "missing outer folds",
    )
    for kind, sub in d.groupby("split"):
        check(
            len(sub) == len(expected) and sub.row.nunique() == len(expected), "coverage"
        )
        pd.testing.assert_frame_equal(
            sub.sort_values("row")[list(expected)].reset_index(drop=True),
            expected,
            check_dtype=False,
        )
    check(np.isfinite(d.select_dtypes("number")).all().all(), "incomplete predictions")
    check(
        (path / "ANSWERS.md").is_file() and (path / "model_results.pdf").is_file(),
        "missing report",
    )
    check(len(list((path / "folds").glob("*.json"))) == 29, "missing fold manifests")
    for r in (0, 1):
        meta = json.loads((run / f"node_{r}.json").read_text())
        check(meta["rank"] == r, "wrong worker")
    check(
        (run / "encoder_test.json").read_bytes()
        == (run / "encoder_test_1.json").read_bytes(),
        "encoder test mismatch",
    )
    meta = [
        json.loads((run / "features" / f"{pid}.json").read_text())
        for pid in expected.subject.unique()
    ]
    warn = [v["subject"] for v in meta if not v["dev_head"]]
    qc = pd.read_csv(path / "quality_control.csv")
    audits = {
        "missing_device_head": warn,
        "max_bad_count": int(qc[["first_n_bad", "second_n_bad"]].values.max()),
        "max_clipped_fraction": float(
            qc[["first_clip_fraction", "second_clip_fraction"]].values.max()
        ),
        "extraction_seconds": sum(v["seconds"] for v in meta),
    }
    write_json(path / "audit.json", audits)
    info = dict(
        python=sys.version,
        platform=platform.platform(),
        job=os.environ.get("SLURM_JOB_ID"),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        packages={
            p.metadata["Name"]: p.version
            for p in importlib.metadata.distributions()
            if p.metadata["Name"]
        },
        code={
            str(p.relative_to(HERE)): digest(p)
            for p in [*HERE.glob("*.py"), HERE / "launch.sh", *INPUT.glob("*")]
        },
    )
    write_json(run / "environment.json", info)
    out = run / "Results.zip"
    tmp = run / "Results.part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for folder in ("observed", "analysis", "features"):
            for p in (run / folder).rglob("*"):
                if p.is_file() and p.suffix not in {".npz", ".tmp", ".new"}:
                    z.write(p, p.relative_to(run))
        for p in (HERE / "simulation").glob("*.csv"):
            z.write(p, Path("simulation") / p.name)
        for p in [HERE / "METHODS.md", HERE / "Clarity-Research-Brief.pdf"]:
            if p.is_file():
                z.write(p, p.name)
        for name in (
            "tests.txt",
            "encoder_test.json",
            "encoder_test_1.json",
            "node_0.json",
            "node_1.json",
            "environment.json",
        ):
            z.write(run / name, name)
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None, "result zip CRC failed")
    tmp.replace(out)
    print("Outcome archive SHA-256", digest(out))


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
