"""Read-only inventory of extracted MEG data. The quick check uses the standard library."""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIF = re.compile(r"\.fiff?(?:\.gz)?$", re.I)
SKIP = re.compile(
    r"empty[\s_-]*room|(?:^|[/\\._ -])(?:empty|room|er|trans|ica|cov|eve|proj|bem|fwd|head|src|inv|epochs?|ave)(?=[/\\._ -]|$)",
    re.I,
)
ID = re.compile(r"R[\s_-]?(\d{4})(?!\d)", re.I)
IGNORE = {
    "__macosx",
    "__pycache__",
    "runs",
    "logs",
    "weights",
    "venv",
    "node_modules",
    "vendor",
}


def participants():
    people = {}
    with (HERE / "inputs" / "paired.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["in_peaks"] == "1":
                people[row["subject"]] = row["group"]
    if Counter(people.values()) != {"main": 25, "control": 12}:
        raise ValueError("Unexpected study participant list.")
    return dict(sorted(people.items()))


def unexpected(exc):
    raise exc


def catalog(data, cohort, verbose=False):
    data = Path(data).resolve()
    if not data.is_dir():
        raise ValueError(f"Folder does not exist: {data}")
    table = {}
    extras = set()
    examples = []
    problems = []
    counts = Counter()
    for root, dirs, files in os.walk(data, onerror=unexpected, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d.casefold() not in IGNORE
        )
        for name in sorted(files):
            if name.startswith(".") or not FIF.search(name):
                continue
            path = Path(root) / name
            rel = path.relative_to(data).as_posix()
            if SKIP.search(rel):
                continue
            if len(examples) < 5:
                examples.append(rel)
            ids = {"R" + n for n in ID.findall(rel)}
            if not ids:
                continue
            if len(ids) > 1:
                problems.append(f"Conflicting IDs on {rel}")
                continue
            pid = next(iter(ids))
            if pid not in cohort:
                extras.add(pid)
                continue
            if path.is_symlink():
                problems.append(f"Symbolic link is not an uploaded recording: {rel}")
                continue
            tag = set()
            for component in path.relative_to(data).parts[:-1]:
                label = re.sub(r"[^a-z0-9]", "", component.lower())
                if label.startswith("megmain"):
                    tag.add("main")
                if label.startswith("megcontrol"):
                    tag.add("control")
            if tag and tag != {cohort[pid]}:
                problems.append(f"Folder and protocol mismatch: {rel}")
                continue
            st = path.stat()
            if st.st_size == 0:
                problems.append(f"Empty file: {rel}")
                continue
            table.setdefault(pid, []).append(
                dict(path=rel, size=st.st_size, mtime_ns=st.st_mtime_ns)
            )
            counts[rel.split("/", 1)[0]] += 1
    missing = sorted(set(cohort) - set(table))
    if missing:
        problems.append("Missing task FIF candidates for " + ", ".join(missing))
        if examples:
            problems.append("Sample paths found: " + " | ".join(examples))
        else:
            problems.append(
                "No task .fif, .fiff, .fif.gz or .fiff.gz files found. Set DATA_DIR to the parent of the extracted folders."
            )
    if verbose:
        print(f"Scanned {data}", file=sys.stderr)
        print(
            "Candidate files by top-level folder: "
            + ", ".join(f"{k} ({v})" for k, v in sorted(counts.items())),
            file=sys.stderr,
        )
        print(
            "Matched {} / {} study participants ({} main, {} control).".format(
                len(table),
                len(cohort),
                sum(cohort[p] == "main" for p in table),
                sum(cohort[p] == "control" for p in table),
            ),
            file=sys.stderr,
        )
        if extras:
            print(
                f"Excluded {len(extras)} ID(s) outside the matched sample.",
                file=sys.stderr,
            )
    if problems:
        raise ValueError("\n".join(problems[:12]))
    return {
        key: sorted(table[key], key=lambda item: item["path"]) for key in sorted(table)
    }


def fingerprint(table):
    return hashlib.sha256(
        json.dumps(table, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def current(data, rec):
    f = Path(data) / rec["path"]
    s = f.stat()
    if f.is_symlink() or (s.st_size, s.st_mtime_ns) != (rec["size"], rec["mtime_ns"]):
        raise ValueError(
            f"File changed after the folder scan: {f}. Finish the upload before relaunching."
        )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", nargs="?", default=HERE.parent, type=Path)
    args = p.parse_args()
    try:
        table = catalog(args.data, participants(), verbose=True)
        print(
            "Folder scan passed. The compute job still needs to verify file contents, channels and event order.",
            file=sys.stderr,
        )
        print(fingerprint(table))
    except (OSError, ValueError) as exc:
        print("Folder check stopped. " + str(exc), file=sys.stderr)
        sys.exit(2)
