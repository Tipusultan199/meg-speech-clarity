"""Validate the result archive, make a local review, and bundle all portable output."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from page import render
from verify import data, require

SOURCE = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(run, wait=False, root=None):
    run = run.resolve()
    file = run / "Results.zip"
    if wait:
        until = time.monotonic() + 48 * 3600
        while not file.exists():
            require(
                time.monotonic() < until,
                "No completed Results.zip within 48 hours. Check worker logs.",
            )
            time.sleep(20)
    require(file.is_file(), "The run has not finished")
    summary = data(file)
    print("Verified all 29 splits, scores, onsets and comparisons", flush=True)
    out = run / "NeurIPS-Results.html"
    records = run / "review.json"
    records.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    out.write_text(render(summary))
    final = run / "NeurIPS-Complete.zip"
    tmp = final.with_suffix(".new")
    # Only include code and public manifests. The results archive itself is private.
    patterns = (
        "*.py",
        "launch.sh",
        "start.sh",
        "requirements-lock.txt",
        "METHODS.md",
        "README.md",
        "SOURCES.md",
        "VERIFICATION.md",
        "tests/test_*.py",
        "review/*.py",
        "review/report.template",
        "vendor/LICENSE-UBM",
        "vendor/universal_brain/*.py",
        "inputs/checkpoints.json",
        "inputs/dryad.json",
    )
    sources = sorted({p for pattern in patterns for p in SOURCE.glob(pattern)})
    manifest = []
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for item in (out, records, file):
            z.write(item, item.name)
        for path in sources:
            require(
                path.is_file() and path.resolve().is_relative_to(SOURCE), "source path"
            )
            name = path.relative_to(SOURCE).as_posix()
            content = path.read_bytes()
            manifest.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            z.writestr("ClarityDuo/" + name, content)
        z.writestr("ClarityDuo/SHA256SUMS", "".join(manifest))
    with ZipFile(tmp) as z:
        require(
            z.testzip() is None and len(z.namelist()) == len(set(z.namelist())),
            "delivery archive failed verification",
        )
    tmp.replace(final)
    print(f"Archive {final} SHA-256 {digest(final)}", flush=True)
    if root:
        root = root.resolve()
        for path in (out, final):
            alias = root / path.name
            try:
                os.link(path, alias)
            except FileExistsError:
                if not path.samefile(alias):
                    print("Left existing file unchanged. Use", path)
            except OSError as err:
                print("Top-level link unavailable", err, "Use", path)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--root", type=Path)
    collect(**vars(p.parse_args()))
