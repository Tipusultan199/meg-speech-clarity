"""Check the published summaries without imports from the training pipeline."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def read_csv(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def equal(x, y, label):
    require(math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-9), label)


def check_holm(rows, field):
    running = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: float(r["p_signflip"]))):
        raw = float(row["p_signflip"])
        require(0 <= raw <= 1, "p-value out of range")
        running = min(1.0, max(running, (len(rows) - i) * raw))
        equal(row[field], running, field)


def compare_summary(row, summary):
    for key, v in summary.items():
        if v is None:
            require(row[key] == "", key)
        elif isinstance(v, str):
            require(row[key] == v, key)
        else:
            equal(row[key], v, key)


def verify():
    review = json.loads((RESULTS / "review.json").read_text())
    metrics = read_csv("metrics.csv")
    contrasts = read_csv("contrasts.csv")
    gaps = read_csv("blind_protocol_gaps.csv")
    require(len(metrics) == review["metrics"] == 405, "metric count")
    require(len(contrasts) == review["tests"] == 53, "contrast count")
    require(len(gaps) == 15, "protocol gaps")
    require(review["pairs"] == 37 * 36 and review["main"] == 25 * 36, "sample size")
    require(sum(r[1] for r in review["cadence"]) == 29, "fold count")
    require(sum(r[0] for r in review["cadence"]) == 37, "listener count")
    seen = {}
    for row in metrics:
        key = (row["split"], row["group"], row["model"])
        require(key not in seen, f"Duplicate metric {key}")
        seen[key] = row
        require(0 <= float(row["mae"]) <= float(row["rmse"]) + 1e-9, f"MAE {key}")
        require(0 <= float(row["mae_low"]) <= float(row["mae_high"]), f"CI {key}")
    for split in ("cross", "listener", "passage"):
        for group, count in (("main", 68), ("control", 67)):
            rows = [k[2] for k in seen if k[:2] == (split, group)]
            require(len(rows) == count, f"Missing models for {split} {group}")
            require(all(("cross", group, m) in seen for m in rows), "model roster")
    for row in review["cross"] + review["transfer"]:
        compare_summary(seen[row.get("split", "cross"), "main", row["model"]], row)
    families = Counter(r["family"] for r in contrasts)
    require(
        families
        == {
            "primary": 16,
            "component": 10,
            "UBM": 5,
            "rating": 2,
            "extra_input": 2,
            "layers": 12,
            "scaling": 6,
        },
        "comparison families",
    )
    unique = {(r["family"], r["test"], r["reference"]): r for r in contrasts}
    require(len(unique) == len(contrasts) == len(review["comparisons"]), "contrast IDs")
    for row in review["comparisons"]:
        r = unique[row["family"], row["test"], row["reference"]]
        compare_summary(r, row)
        test, ref = (seen["cross", "main", r[key]] for key in ("test", "reference"))
        require(test["target"] == ref["target"], "mixed targets")
        equal(
            float(ref["mae"]) - float(test["mae"]),
            r["mae_reduction"],
            "effect direction",
        )
        require(float(r["low"]) <= float(r["high"]), "interval order")
    check_holm(contrasts, "holm_all")
    for family in families:
        check_holm(
            [r for r in contrasts if r["family"] == family], "holm_within_family"
        )
    for row in gaps:
        equal(float(row["main"]) - float(row["control"]), row["gap"], "group gap")
    beh = {
        r["contrast"]: r
        for r in read_csv("behavioral_contrasts.csv")
        if r["cohort"] == "matched"
    }
    for row in review["behavior"]:
        compare_summary(beh[row["contrast"]], row)
    for row in read_csv("ratings_summary.csv"):
        equal(int(row["listeners"]) * 36, row["pairs"], "rating pairs")
        equal(float(row["after"]) - float(row["before"]), row["gain"], "gain")
        equal(row["gain"], beh[row["group"]]["estimate"], "cohort mean")
    main = [r for r in contrasts if r["family"] == "primary"]
    wins = sum(
        float(r["mae_reduction"]) > 0 and float(r["holm_within_family"]) < 0.05
        for r in main
    )
    print(
        "Verified 405 summary rows, 53 paired MAE differences and both Holm corrections."
    )
    print(
        f"Primary comparisons favoring the proposal at family-adjusted p < .05: {wins}/{len(main)}"
    )
    for name in ("protocol_median", "paired_control", "base_delta", "shifted_labels"):
        print(f"{name:18} MAE {float(seen['cross', 'main', name]['mae']):.6f}")
    return main


def plot(rows):
    """Generate an accessible SVG from the primary rows only."""
    names = {
        "protocol_median": "Training median",
        "protocol_mean": "Training mean",
        "speech": "Speech features",
        "time_ridge": "Time-domain ridge",
        "power_delta": "Power difference",
        "trf_delta": "TRF difference",
        "cnn": "CNN",
        "transformer": "Transformer",
        "omni_delta": "BrainOmni",
        "random_delta": "Random Base",
        "base_delta": "UBM Base difference",
        "base_concat": "UBM Base concatenation",
        "base_rbf": "UBM Base RBF",
        "plain_mkl": "Linear kernel mixture",
        "selected_layer": "Selected layer",
        "main_only": "Main group only",
    }

    def x(effect):
        return 530 + 1800 * float(effect)

    require(
        all(float(row["holm_within_family"]) >= 0.05 for row in rows),
        "Update the chart text for a changed primary outcome",
    )
    a = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 682" role="img" aria-labelledby="t d">',
        '<title id="t">Paired model versus 16 references</title>',
        '<desc id="d">Mean absolute error of the reference minus that of the paired model. Horizontal lines are unadjusted crossed bootstrap intervals. No primary comparison passes the family correction.</desc>',
        '<rect width="940" height="682" rx="14" fill="#f7f9fb"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#152e43">',
    ]

    def label(xx, yy, t, size=15, anchor="start", color="#152e43", weight=400):
        a.append(
            f'<text x="{xx}" y="{yy}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{t}</text>'
        )

    label(30, 39, "How does the paired model compare?", 25, weight=700)
    label(
        30,
        66,
        "New listeners and passages  /  900 paired ratings  /  95% crossed bootstrap intervals",
        16,
        color="#436077",
    )
    label(30, 105, "Reference", 15, weight=700)
    label(385, 105, "Lower error for reference", 14, "middle", "#994218", 700)
    label(674, 105, "Lower error for paired model", 14, "middle", "#006861", 700)
    label(902, 105, "Δ MAE", 15, "end", weight=700)
    for j in range(0, 16, 2):
        a.append(
            f'<rect x="15" y="{119 + j * 29}" width="910" height="29" rx="3" fill="#eaf0f5"/>'
        )
    for v in [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]:
        c = "#4b6477" if v == 0 else "#cedae3"
        a.append(f'<path d="M{x(v)} 118V585" stroke="{c}" stroke-width="1.3"/>')
        label(x(v), 608, f"{v:+.2f}" if v else "0", 14, "middle", "#3b5265")
    for j, r in enumerate(sorted(rows, key=lambda r: float(r["mae_reduction"]))):
        y = 134 + j * 29
        v = float(r["mae_reduction"])
        c = "#a04319" if v < 0 else "#006b66"
        l, h = x(r["low"]), x(r["high"])
        label(30, y + 5, names[r["reference"]], 15)
        a.append(
            f'<path d="M{l:.2f} {y}H{h:.2f} M{l:.2f} {y - 4}v8 M{h:.2f} {y - 4}v8" stroke="{c}" stroke-width="1.7"/>'
        )
        a.append(f'<circle cx="{x(v):.2f}" cy="{y}" r="4.5" fill="{c}"/>')
        label(902, y + 5, f"{v:+.4f}", 15, "end", c, 700)
    label(
        30,
        640,
        "Δ MAE = reference error − paired model error, in rating points. Intervals are unadjusted.",
        15,
    )
    label(
        30,
        663,
        "No comparison reached p < 0.05 after Holm correction across these 16 tests.".replace(
            "<", "&lt;"
        ),
        15,
        color="#436077",
    )
    a.append("</g></svg>")
    (RESULTS / "comparison.svg").write_text("\n".join(a) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure", action="store_true", help="regenerate results/comparison.svg"
    )
    args = parser.parse_args()
    primary = verify()
    if args.figure:
        plot(primary)
