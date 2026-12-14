"""Nested grouped evaluation. Outer labels never enter kernel selection or early stopping."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import analyze
from baseline import simple
from learn import kernel_run, select
from scratch_models import deep
from study import SEED, SIZES, check, folds, ratings, write_json


def read_features(folder, f):
    check(
        json.loads((folder / "complete.json").read_text())["subjects"]
        == f.subject.unique().tolist(),
        "features incomplete",
    )
    allx = {}
    qc = []
    keys = ("power", "qc", "trf", "raw50", "omni", "random", *SIZES)
    for pid, block in f.groupby("subject", sort=False):
        with np.load(folder / f"{pid}.npz", allow_pickle=False) as z:
            for k in keys:
                v = z[k]
                check(
                    v.shape[:2] == (36, 2) and np.isfinite(v).all(),
                    f"malformed feature {pid} {k}",
                )
                if k not in allx:
                    allx[k] = np.empty((len(f), *v.shape[1:]), dtype=np.float32)
                allx[k][block.index] = v
            t = block[["subject", "group", "passage"]].copy()
            for j, stage in enumerate(("first", "second")):
                t[stage + "_start_sample"] = z["onsets"][:, j]
                for k, label in enumerate(
                    ["rms_SI", "max_SI", "n_bad", "clip_fraction", "median_ptp_SI"]
                ):
                    t[stage + "_" + label] = z["qc"][:, j, k]
            qc.append(t)
    allx["qc"][:, :, [0, 1, 4]] *= 1.0e12
    return allx, pd.concat(qc)


def run_folds(f, x, outdir, device, small=False, rank=None, merge_only=False):
    check(
        rank in (0, 1, None) and not (rank is not None and merge_only), "invalid role"
    )
    outdir.mkdir(parents=True, exist_ok=True)
    cdir = outdir / "folds"
    cdir.mkdir(exist_ok=True)
    frames = []
    splitlog = []
    for kind in ("cross", "listener", "passage"):
        for j, (name, tr, te) in enumerate(
            folds(f, kind, ns=2 if small else 5, npas=2 if small else 4)
        ):
            start = time.monotonic()
            # A deterministic group-block inner holdout. Indices are local to outer training.
            inside = list(
                folds(
                    f.iloc[tr].reset_index(drop=True),
                    kind,
                    ns=2 if small else 4,
                    npas=2 if small else 3,
                    seed=SEED + 13 + j,
                )
            )
            _, ti, vi = inside[j % len(inside)]
            itr, iva = tr[ti], tr[vi]
            record = dict(
                fold=name,
                train=tr.tolist(),
                test=te.tolist(),
                inner_train=itr.tolist(),
                inner_valid=iva.tolist(),
            )
            splitlog.append(record)
            if rank is not None and (len(splitlog) - 1) % 2 != rank:
                continue
            dest = cdir / f"{name}.csv"
            if dest.exists():
                meta = json.loads((cdir / f"{name}.json").read_text())
                check(all(meta[k] == v for k, v in record.items()), "stale fold split")
                part = pd.read_csv(dest, index_col="row", float_precision="round_trip")
                check(
                    (part.fold == name).all() and (part.split == kind).all(),
                    "wrong fold",
                )
                check(
                    np.isfinite(part.select_dtypes("number")).all().all(),
                    "nonfinite cached values",
                )
                pd.testing.assert_frame_equal(
                    part[list(f)].reset_index(drop=True),
                    f.iloc[te].reset_index(drop=True),
                    check_dtype=False,
                )
                check(part.index.tolist() == te.tolist(), "stale fold cache")
            else:
                check(not merge_only, f"Missing predictions for {name}")
                print("Fitting", name, len(tr), len(te), flush=True)
                choices, losses = select(f, x, itr, iva)
                p, w = kernel_run(f, x, tr, te, choices)
                d, log = deep(
                    f,
                    x["raw50"],
                    tr,
                    te,
                    itr,
                    iva,
                    device,
                    **({"epochs": 1, "seeds": (SEED,)} if small else {}),
                )
                y = simple(f.iloc[tr], f.iloc[te])
                y.update({k: z[0] for k, z in p.items()})
                y.update(d)
                chosen_layer = min(
                    (k for k in losses if k.startswith("layer_")),
                    key=lambda k: min(losses[k]),
                )
                y["selected_layer"] = y[chosen_layer]
                y["rating_difference"] = y["rating_second"] - y["rating_first"]
                check(
                    np.isfinite(np.array(list(y.values()))).all(),
                    "nonfinite predictions",
                )
                part = f.iloc[te].copy().assign(fold=name, split=kind, **y)
                part.index.name = "row"
                write_json(
                    cdir / f"{name}.json",
                    dict(
                        **record,
                        seconds=time.monotonic() - start,
                        chosen_layer=chosen_layer,
                        alpha=choices,
                        inner_loss=losses,
                        layer_weights=w.tolist(),
                        scratch=log,
                    ),
                )
                tmp = dest.with_suffix(".tmp")
                part.to_csv(tmp)
                tmp.replace(dest)
            frames.append(part)
    df = pd.concat(frames, axis=0)
    if rank is not None:
        write_json(
            outdir / f"folds_{rank}.json", [z["fold"] for z in splitlog[rank::2]]
        )
        return df
    check(
        all(list(a.columns) == list(frames[0].columns) for a in frames),
        "model list differs across folds",
    )
    if merge_only:
        for r in (0, 1):
            check(
                json.loads((outdir / f"folds_{r}.json").read_text())
                == [a["fold"] for a in splitlog[r::2]],
                "wrong worker manifest",
            )
    write_json(outdir / "splits.json", splitlog)
    check(
        len(df) == len(f) * 3
        and not df.duplicated(["subject", "passage", "split"]).any(),
        "OOF coverage failed",
    )
    df.to_csv(outdir / "predictions.csv", index_label="row")
    return df


def evaluate(folder, outdir, device, rank=None, merge_only=False):
    f = ratings()
    outdir.mkdir(parents=True, exist_ok=True)
    x, qc = read_features(folder, f)
    if rank is None:
        qc.to_csv(outdir / "quality_control.csv", index=False)
    print({k: v.shape for k, v in x.items()}, flush=True)
    df = run_folds(f, x, outdir, device, rank=rank, merge_only=merge_only)
    if rank is None:
        analyze(df, outdir, qc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("outdir", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank", type=int, choices=[0, 1])
    p.add_argument("--merge-only", action="store_true")
    evaluate(**vars(p.parse_args()))
