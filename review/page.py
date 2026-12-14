"""Generate a portable, aggregate-only review of checked results."""

import json
import sys
from html import escape as e
from pathlib import Path
from string import Template

NAMES = {
    "protocol_median": "Training median by protocol",
    "protocol_mean": "Training mean by protocol",
    "speech": "Audio features",
    "time_ridge": "Sensor time series",
    "power_delta": "Band power change",
    "trf_delta": "TRF change",
    "cnn": "CNN",
    "transformer": "Transformer",
    "omni_delta": "BrainOmni change",
    "random_delta": "Random Base change",
    "base_delta": "UBM Base change",
    "base_concat": "UBM Base concatenation",
    "base_rbf": "UBM Base RBF",
    "plain_mkl": "Uniform linear layer kernel",
    "selected_layer": "Validation-selected layer",
    "main_only": "Main-only Base",
    "paired_control": "Proposed paired kernel",
    "no_control": "Without control penalty",
    "no_context": "Without context",
    "no_gain_protection": "Without gain protection",
    "uniform_layers": "Uniform layer weights",
    "no_double_center": "Without double centering",
    "last_only": "Final layer only",
    "shifted_labels": "Shifted training labels",
    "qc_delta": "Signal quality change",
    "before_only": "First presentation only",
    "after_only": "Second presentation only",
    "paired_plus_first": "Paired kernel + first rating",
    "first_rating": "First rating",
    "speech_first": "Audio + first rating",
    "base_blind": "Base without protocol label",
    "paired_blind": "Paired kernel without protocol label",
    "gain": "Observed gain",
    "speech_blind": "Audio without protocol label",
    "grand_mean": "Pooled mean",
    "xtiny_delta": "UBM XTiny",
    "tiny_delta": "UBM Tiny",
    "small_delta": "UBM Small",
}


def label(m):
    return e(NAMES.get(m, m.replace("_", " ")))


def val(x, prec=3):
    if x is None:
        return "—"
    return f"{x:.{prec}f}"


def interval(row, pre=""):
    return f"{val(row[pre + 'low'])} to {val(row[pre + 'high'])}"


def table(header, rows, klass=""):
    return (
        '<div class="scroll"><table class="'
        + klass
        + '"><thead><tr>'
        + "".join("<th>" + x + "</th>" for x in header)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + v + "</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def render(o):
    met = {x["model"]: x for x in o["cross"]}

    def mae(m):
        return val(met[m]["mae"])

    def cmp(t, r):
        return next(
            v for v in o["comparisons"] if v["test"] == t and v["reference"] == r
        )

    def contrast(r):
        return cmp("paired_control", r)

    def pval(x):
        return f"{x:.4g}"

    def effects(family):
        rows = [x for x in o["comparisons"] if x["family"] == family]
        span = max(abs(x[k]) for x in rows for k in ("low", "high")) or 1

        def plot(x):
            a, b, t = [50 + 48 * x[k] / span for k in ("low", "high", "mae_reduction")]
            return f'<div class="track" aria-hidden="true"><span style="left:{a:.3f}%;width:{b - a:.3f}%"></span><b style="left:{t:.3f}%"></b></div>'

        return table(
            [
                "Reference",
                "MAE",
                "Δ MAE",
                "← Ref. &nbsp; | &nbsp; Proposed →",
                "95% interval",
                "Wins¹",
                "Holm p²",
            ],
            [
                [
                    label(x["reference"]),
                    mae(x["reference"]),
                    f"{x['mae_reduction']:+.3f}",
                    plot(x),
                    interval(x),
                    f"{round(x['win_fraction'] * 25)}/25",
                    pval(x["holm_within_family"]),
                ]
                for x in rows
            ],
            "effects",
        )

    def readout(r):
        c = contrast(r)
        change = c["mae_reduction"]
        direction = "lower" if change > 0 else "higher"
        ref = {
            "protocol_median": "the training median by protocol",
            "base_delta": "the UBM Base change probe",
            "no_control": "the same model with the control penalty removed",
        }[r]
        txt = f"{abs(change):.4f} points {direction}" if change != 0 else "the same"
        return f"The proposed model’s MAE was {txt} compared with {ref} (family Holm p = {pval(c['holm_within_family'])})."

    def link(t, r):
        c = cmp(t, r)
        return f"Δ MAE {c['mae_reduction']:+.3f} ({interval(c)}), family Holm p = {pval(c['holm_within_family'])}."

    c = met["paired_control"]
    main = [v for v in o["comparisons"] if v["family"] == "primary"]
    pos = sum(x["holm_within_family"] < 0.05 and x["mae_reduction"] > 0 for x in main)
    neg = sum(x["holm_within_family"] < 0.05 and x["mae_reduction"] < 0 for x in main)
    tr = {(x["model"], x["split"]): val(x["mae"]) for x in o["transfer"]}
    gaps = {x["model"]: x for x in o["gaps"]}
    g = next(b for b in o["behavior"] if b["contrast"] == "main_minus_control")
    layers = sorted((x for x in met if x.startswith("layer_")))
    best = min(layers, key=lambda m: met[m]["mae"])

    def ladder(names):
        return table(
            ["Probe", "MAE", "95% interval", "RMSE", "R²", "Centered r"],
            [
                [
                    label(m),
                    mae(m),
                    interval(met[m], "mae_"),
                    val(met[m]["rmse"]),
                    val(met[m]["r2"]),
                    val(met[m]["centered_r"]),
                ]
                for m in names
            ],
        )

    chart = table(
        ["Model", "New listeners", "New passages", "Both new"],
        [
            [label(m)] + [tr[m, k] for k in ("listener", "passage", "cross")]
            for m in [
                "protocol_median",
                "speech",
                "base_delta",
                "cnn",
                "transformer",
                "paired_control",
            ]
        ],
    )
    gap_table = table(
        ["Model", "Main − control", "95% interval"],
        [
            [label(m), val(gaps[m]["gap"]), interval(gaps[m])]
            for m in ("gain", "speech_blind", "base_blind", "paired_blind")
        ],
    )
    details = table(
        [
            "Test / reference",
            "Δ MAE",
            "95% interval",
            "Raw p",
            "Holm by family",
            "Holm overall",
        ],
        [
            [
                e(t["test"]) + " / " + e(t["reference"]),
                val(t["mae_reduction"], 4),
                interval(t),
                pval(t["p_signflip"]),
                pval(t["holm_within_family"]),
                pval(t["holm_all"]),
            ]
            for t in o["comparisons"]
        ],
    )
    s = Template((Path(__file__).with_name("report.template")).read_text())
    return s.substitute(
        mae=mae("paired_control"),
        ci=interval(c, "mae_"),
        median=mae("protocol_median"),
        base=mae("base_delta"),
        n=len(main),
        pos=pos,
        neg=neg,
        neutral=len(main) - pos - neg,
        cmp_median=readout("protocol_median"),
        cmp_base=readout("base_delta"),
        gain=val(g["estimate"]),
        gci=interval(g, "ci_"),
        primary=effects("primary"),
        ablations=effects("component"),
        corr=val(c["centered_r"]),
        r2=val(c["r2"]),
        ctrl=readout("no_control"),
        neural=link("base_delta", "random_delta"),
        layer=int(best.split("_")[1]),
        layermae=mae(best),
        selected=mae("selected_layer"),
        probes=ladder(layers),
        gaps=gap_table,
        transfer=chart,
        sizes=ladder(["xtiny_delta", "tiny_delta", "small_delta", "base_delta"]),
        size_test=link("base_delta", "xtiny_delta"),
        privileged=ladder(["first_rating", "speech_first", "paired_plus_first"]),
        extra=link("paired_plus_first", "first_rating"),
        full=ladder(list(m for m in met if met[m]["target"] == "gain")),
        first=link("rating_first", "rating_null_first"),
        second=link("rating_second", "rating_null_second"),
        absolute=ladder(
            ["rating_null_first", "rating_first", "rating_null_second", "rating_second"]
        ),
        full_tests=details,
        tests=o["tests"],
        metrics=o["metrics"],
        n_bad=o["qc"]["nonzero"],
        max_bad=o["qc"]["max_bad"],
        clipped=f"{o['qc']['max_clip']:.4%}",
        no_head=o["qc"]["no_head"],
        sha=o["sha256"],
    )


if __name__ == "__main__":
    obj = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(render(obj))
