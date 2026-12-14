import json

import pandas as pd
import pytest

from folders import fingerprint, participants
from meg import assigned, combine
from study import folds, ratings, write_json


def test_two_partitions():
    cohort = participants()
    a, b = (assigned(cohort, r) for r in (0, 1))
    assert len(a) == 19 and len(b) == 18 and not set(a) & set(b)
    assert sorted(a + b) == sorted(cohort)
    assert [sum(cohort[pid] == "control" for pid in x) for x in (a, b)] == [6, 6]
    names = [
        name
        for task in ("cross", "listener", "passage")
        for name, _, _ in folds(ratings(), task)
    ]
    assert len(names[::2]) == 15 and len(names[1::2]) == 14 and len(set(names)) == 29


def test_join_rejects_reordered_channels_and_overlapping_ids(tmp_path):
    cohort = {"A": "main", "B": "main"}
    table = {"A": [], "B": []}

    def write(r, pid, reverse=False):
        row = dict(
            channels=list(range(157))[:: -1 if reverse else 1],
            group="main",
            pairs=36,
            onsets=[[0, 45000]] * 36,
        )
        write_json(
            tmp_path / f"audit_{r}.json",
            dict(
                inventory=fingerprint(table), recordings={pid: row}, integrity="fixture"
            ),
        )

    write(0, "A")
    write(1, "A")
    with pytest.raises(ValueError, match="shard"):
        combine(tmp_path, cohort, table, "audit")
    write(1, "B", True)
    with pytest.raises(ValueError, match="channel"):
        combine(tmp_path, cohort, table, "audit")
    write(1, "B")
    combine(tmp_path, cohort, table, "audit")
    assert (
        len(json.loads((tmp_path / "folder_audit.json").read_text())["recordings"]) == 2
    )


def test_static_shards_equal_serial(tmp_path):
    from test_study import toy

    from evaluate import run_folds

    f, x = toy()
    serial = run_folds(f, x, tmp_path / "single", "cpu", small=True)
    part = tmp_path / "two"
    first = run_folds(f, x, part, "cpu", small=True, rank=0)
    assert not (part / "predictions.csv").exists()
    with pytest.raises(ValueError, match="Missing predictions"):
        run_folds(f, None, part, "cpu", small=True, merge_only=True)
    second = run_folds(f, x, part, "cpu", small=True, rank=1)
    assert set(first.fold).isdisjoint(set(second.fold))
    merged = run_folds(f, None, part, "cpu", small=True, merge_only=True)
    pd.testing.assert_frame_equal(
        merged, serial, check_dtype=False, check_exact=False, atol=1.0e-7
    )
    file = next((part / "folds").glob("*.json"))
    rec = json.loads(file.read_text())
    rec["inner_valid"] = []
    write_json(file, rec)
    with pytest.raises(ValueError, match="stale fold"):
        run_folds(f, None, part, "cpu", small=True, merge_only=True)


def test_precision_restored():
    import torch

    from encoders import omni_ieee

    handles = [
        torch.backends.cudnn.conv,
        type(torch.backends.cudnn).rnn,
        torch.backends.cuda.matmul,
    ]
    before = [h.fp32_precision for h in handles]
    with omni_ieee("cpu"):
        assert all(h.fp32_precision == "ieee" for h in handles)
    assert [h.fp32_precision for h in handles] == before
