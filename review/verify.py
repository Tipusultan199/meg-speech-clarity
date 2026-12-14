"""Review a completed ClarityDuo archive. No model training and no subject IDs in the summary."""

import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def data(file):
    archive = Path(file)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "ZIP CRC failed")

        def table(k):
            return pd.read_csv(
                io.BytesIO(z.read(k + ".csv")), float_precision="round_trip"
            )

        def obj(k):
            return json.loads(z.read(k + ".json"))

        df = table("analysis/predictions")
        scores = table("analysis/metrics")
        contrasts = table("analysis/contrasts")
        gap = table("analysis/blind_protocol_gaps")
        qc = table("analysis/quality_control")
        beh = table("observed/behavioral_contrasts")
        splits = obj("analysis/splits")
        audit = obj("features/folder_audit")
        times = []
        for r in (0, 1):
            participants = obj(f"features/features_{r}")["subjects"]
            assigned = obj(f"analysis/folds_{r}")
            require(
                len(participants) == 19 - r and len(assigned) == 15 - r,
                "unexpected work count",
            )
            require(
                assigned == [v["fold"] for v in splits[r::2]], "bad fold assignment"
            )
            times.append(
                [
                    len(participants),
                    len(assigned),
                    sum(obj(f"features/{pid}")["seconds"] for pid in participants),
                    sum(obj(f"analysis/folds/{name}")["seconds"] for name in assigned),
                ]
            )
        require(
            len(splits) == 29 and len({s["fold"] for s in splits}) == 29,
            "missing folds",
        )
        require(
            len(df) == 3 * 1332 and set(df.split) == {"cross", "passage", "listener"},
            "coverage",
        )
        require(
            not df.duplicated(["subject", "passage", "split"]).any(), "duplicate rows"
        )
        require(
            len(qc) == 1332 and not qc.duplicated(["subject", "passage"]).any(),
            "QC duplicates",
        )
        require(
            np.isfinite(qc.select_dtypes("number")).all().all(), "invalid signal QC"
        )
        ref = df.query("split=='cross'").set_index("row").sort_index()
        require(
            ref.index.tolist() == list(range(1332))
            and ref.subject.nunique() == 37
            and ref.passage.nunique() == 36,
            "expected rectangle",
        )
        require((ref["second"] - ref["first"] == ref.gain).all(), "gain identity")
        require(set(audit["recordings"]) == set(ref.subject), "audit identity")
        for uid, rec in audit["recordings"].items():
            rows = qc.loc[qc.subject == uid].sort_values("passage")
            require(
                np.array_equal(
                    rows[["first_start_sample", "second_start_sample"]], rec["onsets"]
                ),
                "QC onset mismatch",
            )
            require(
                rec["n_meg"] == 157 and rec["hz"] == 1000 and rec["pairs"] == 36,
                "raw axes",
            )
        for k, rows in df.groupby("split"):
            cols = ["subject", "passage", "group", "first", "second", "gain"]
            pd.testing.assert_frame_equal(
                rows.set_index("row").sort_index()[cols], ref[cols]
            )
        for rec in splits:
            fold = rec["fold"]
            sub = df.loc[df.fold == fold]
            kind = fold.split("_")[0]
            require(
                set(sub.split) == {kind} and sub.row.tolist() == rec["test"],
                "row order",
            )
            outer = set(rec["train"])
            require(
                (set(rec["inner_train"]) | set(rec["inner_valid"])) <= outer,
                "nested selection",
            )
            for a, b in (("train", "test"), ("inner_train", "inner_valid")):
                left, right = ref.loc[rec[a]], ref.loc[rec[b]]
                require(
                    len(left) > 0
                    and len(right) > 0
                    and set(left.index).isdisjoint(right.index),
                    "row leakage",
                )
                for key in ("subject", "passage"):
                    if (key == "subject" and kind != "passage") or (
                        key == "passage" and kind != "listener"
                    ):
                        require(
                            set(left[key]).isdisjoint(right[key]),
                            "shared held-out group",
                        )
            train = ref.loc[rec["train"]]
            for g, test in sub.groupby("group"):
                y = train.loc[train.group == g, "gain"]
                require(
                    np.allclose(test.protocol_mean, y.mean())
                    and np.allclose(test.protocol_median, y.median()),
                    "reference fit outside training",
                )
        for row in scores.itertuples():
            sample = df[(df.group == row.group) & (df.split == row.split)]
            y = sample[row.target].to_numpy()
            pred = sample[row.model].to_numpy()
            require(
                np.isfinite(pred).all()
                and abs(np.mean(abs(y - pred)) - row.mae) < 1.0e-10,
                "MAE error",
            )
        a = ref[ref.group == "main"]
        require(len(a) == 900, "main group")
        for c in contrasts.itertuples():
            target = dict(rating_first="first", rating_second="second").get(
                c.test, "gain"
            )
            y = a[target]
            diff = abs(a[c.reference] - y) - abs(a[c.test] - y)
            require(
                abs(diff.mean() - c.mae_reduction) < 1.0e-10, "paired contrast error"
            )

        def adjusted(d):
            p = d.p_signflip.to_numpy()
            ids = np.argsort(p)
            q = np.empty_like(p)
            q[ids] = np.minimum(
                1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[ids])
            )
            return q

        require(
            np.allclose(adjusted(contrasts), contrasts.holm_all), "global adjustment"
        )
        for _, d in contrasts.groupby("family"):
            require(np.allclose(adjusted(d), d.holm_within_family), "family adjustment")
        flags = qc[["first_n_bad", "second_n_bad"]].to_numpy()
        clipped = qc[["first_clip_fraction", "second_clip_fraction"]].to_numpy()

        # Dump only aggregate quantities. Do not emit raw file paths or individual IDs.
        def rows(d, fields):
            return json.loads(
                d[fields.split()].to_json(orient="records", double_precision=10)
            )

        return dict(
            sha256=digest,
            tests=len(contrasts),
            metrics=len(scores),
            pairs=len(qc),
            main=len(a),
            qc=dict(
                nonzero=int((flags > 0).sum()),
                max_bad=int(flags.max()),
                max_clip=float(clipped.max()),
                no_head=sum(
                    not v["head_transform"] for v in audit["recordings"].values()
                ),
            ),
            cadence=times,
            behavior=rows(
                beh[beh.cohort == "matched"],
                "contrast estimate ci_low ci_high holm3_per_cohort",
            ),
            cross=rows(
                scores.query('split=="cross" and group=="main"'),
                "model target mae mae_low mae_high rmse r2 centered_r",
            ),
            transfer=rows(
                scores.query(
                    'group=="main" and model in ["protocol_median","base_delta","paired_control","cnn","transformer","speech"]'
                ),
                "model split mae mae_low mae_high",
            ),
            gaps=rows(gap.query('split=="cross"'), "model gap low high"),
            comparisons=rows(
                contrasts,
                "family test reference mae_reduction low high win_fraction p_signflip holm_within_family holm_all",
            ),
        )


if __name__ == "__main__":
    file = Path(sys.argv[1]).resolve()
    obj = data(file)
    out = file.parent / "review.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=1))
    os.replace(tmp, out)
    print(
        "Checked 29 split definitions, all error scores, paired effects, Holm corrections and onsets",
        out,
    )
