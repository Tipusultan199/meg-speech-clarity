"""Uncertainty checks for the small-archive results. These are all exploratory."""

import itertools

import numpy as np
import pandas as pd

from study import (
    SEED,
    as_panel,
    boot_mean,
    boot_weights,
    holm,
    interval,
    sign_test,
    write_json,
)


def extra(f, predictions, out):
    a, b = [
        as_panel(s, s.gain) for s in (f[f.group == "main"], f[f.group == "control"])
    ]
    diffs = [
        np.delete(a, [i, j], axis=0).mean() - b.mean()
        for i, j in itertools.combinations(range(len(a)), 2)
    ]
    a6 = a.reshape(len(a), 6, 6).mean(2)
    b6 = b.reshape(len(b), 6, 6).mean(2)
    w = boot_weights(len(a), 6, 19999)
    w2 = (boot_weights(len(b), 6, 19999, seed=SEED + 1)[0], w[1])
    lo, hi = interval(boot_mean(a6, w) - boot_mean(b6, w2))
    write_json(
        out / "robustness.json",
        dict(
            leave_two_main_out_sets=len(diffs),
            min_gap=min(diffs),
            max_gap=max(diffs),
            block_boot_low=lo,
            block_boot_high=hi,
            block_length=6,
        ),
    )
    sub = predictions.query("split=='cross' and group=='main'")
    w = boot_weights(25, 36)
    rows = []
    for k, base in [
        ("speech", "protocol_mean"),
        ("speech", "protocol_median"),
        ("first_rating", "protocol_median"),
        ("speech_first", "first_rating"),
        ("order", "protocol_mean"),
    ]:
        d = as_panel(sub, abs(sub.gain - sub[base]) - abs(sub.gain - sub[k]))
        l = d.mean(1)
        lo, hi = interval(boot_mean(d, w))
        rows.append(
            dict(
                model=k,
                reference=base,
                mae_reduction=l.mean(),
                low=lo,
                high=hi,
                n_listeners_better=int((l > 0).sum()),
                p_signflip=sign_test(l),
            )
        )
    tab = pd.DataFrame(rows)
    tab["holm5"] = holm(tab.p_signflip)
    tab.to_csv(out / "baseline_contrasts.csv", index=False)
