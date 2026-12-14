"""Acquire pinned weights, with partial downloads and SHA-256."""

import argparse
import json
import shutil
import time
from pathlib import Path

import requests

from study import INPUT, check, digest


def acquire(path, meta):
    def valid(p):
        return (
            p.is_file()
            and p.stat().st_size == meta["size"]
            and digest(p) == meta["sha256"]
        )

    if path.exists():
        print("Checking", path, flush=True)
        check(
            valid(path),
            f"{path} failed SHA-256 or size check. Existing file left intact.",
        )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    for attempt in range(4):
        if valid(tmp):
            tmp.replace(path)
            return
        offset = (
            tmp.stat().st_size
            if tmp.exists() and tmp.stat().st_size < meta["size"]
            else 0
        )
        check(
            shutil.disk_usage(path.parent).free > meta["size"] - offset,
            "Insufficient available disk space",
        )
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            print(f"Downloading {path.name} from byte {offset}", flush=True)
            with requests.get(
                meta["url"], headers=headers, stream=True, timeout=(45, 210)
            ) as response:
                if response.status_code in (401, 403):
                    raise RuntimeError(
                        f"Access denied to {path.name}. Verify access to the pinned model weights."
                    )
                response.raise_for_status()
                append = offset and response.status_code == 206
                if append:
                    check(
                        response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ),
                        "inconsistent resume range",
                    )
                with tmp.open("ab" if append else "wb") as f:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        f.write(chunk)
                        check(f.tell() <= meta["size"], "unexpected download size")
            if valid(tmp):
                tmp.replace(path)
                return
            if tmp.stat().st_size >= meta["size"]:
                raise ValueError(f"Wrong SHA-256 for {path.name}")
        except requests.RequestException as e:
            print("Network error", type(e).__name__, path.name, flush=True)
        time.sleep(2**attempt)
    raise RuntimeError(
        f"Download incomplete for {path.name}. Verify storage and access. Partial downloads are retained."
    )


def fetch(weights):
    for fn, h in json.loads((INPUT / "audit.json").read_text())["digests"].items():
        check(digest(INPUT / fn) == h, "Modified input " + fn)
    for key, model in json.loads((INPUT / "checkpoints.json").read_text()).items():
        for name, meta in model["files"].items():
            meta["url"] = (
                f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}"
            )
            acquire(weights / key / name, meta)
    print("Verified small study inputs and pinned model files", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    fetch(**vars(p.parse_args()))
