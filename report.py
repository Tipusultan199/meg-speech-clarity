"""Regenerate the four-page research brief from measured results and the labelled simulation."""

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from study import HERE

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
R = Path(os.getenv("OBSERVED_DIR", HERE / "results"))
S = HERE / "simulation"
ink = "#142D43"
teal = "#006E69"
orange = "#AA4A1C"
grey = "#4E6474"
light = "#E4EDF1"
fog = "#F0F6F7"
blue = "#265D92"
W = 612
H = 792


def txt(x, y, s, size=10, c=ink, b=False, ha="left", **params):
    fig.text(
        x / W,
        1 - y / H,
        str(s),
        fontsize=size,
        color=c,
        fontweight="bold" if b else "normal",
        ha=ha,
        va="top",
        linespacing=1.4,
        **params,
    )


def line(x, y, w, h=1, c=light):
    fig.add_artist(
        Rectangle(
            (x / W, 1 - (y + h) / H),
            w / W,
            h / H,
            facecolor=c,
            edgecolor="none",
            zorder=-1,
            transform=fig.transFigure,
        )
    )


def axes(x, y, w, h):
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.tick_params(labelsize=8.3, colors=grey, length=0, pad=5)
    for k in ("bottom", "left"):
        a.spines[k].set_color(light)
    return a


def page(i, section, title, subtitle):
    global fig
    fig = plt.figure(figsize=(8.5, 11))
    txt(38, 28, "SPEECH PERCEPTION    /    RESEARCH BRIEF", 8, teal, True)
    txt(574, 28, section.upper(), 8, grey, True, "right")
    line(38, 46, 536, 1.5, teal)
    txt(38, 63, title, 20, ink, True)
    txt(38, 98, subtitle, 10, grey)
    line(38, 751, 536)
    txt(38, 762, "Paired speech study     •     Dryad 10.5061/dryad.sbcc2frd6", 8, grey)
    txt(574, 762, f"{i}   /   4", 8, grey, True, "right")


def end(pdf):
    pdf.savefig(fig)
    plt.close(fig)


def table(y, head, rows, space=22):
    line(38, y - 5, 536, space, ink)
    for x, v in head:
        txt(x, y, v, 8.4, "white", True, "left" if x == 46 else "right")
    for i, row in enumerate(rows):
        yy = y + space * (i + 1)
        if i % 2 == 0:
            line(38, yy - 5, 536, space, fog)
        for (x, _), v in zip(head, row):
            txt(x, yy, v, 9, ink, False, "left" if x == 46 else "right")
    line(38, y + space * (len(rows) + 1) - 5, 536)


def callout(y, head, body, h=61):
    line(38, y, 536, h, c=fog)
    line(38, y, 3, h, c=teal)
    txt(51, y + 9, head, 10, teal, True)
    txt(51, y + 26, body, 9.2)


def emit(path):
    with PdfPages(
        path,
        metadata={
            "Title": "Predicting changes in speech clarity from paired brain recordings",
            "Author": "Research project",
        },
    ) as pdf:
        summary = pd.read_csv(R / "ratings_summary.csv").set_index("group")
        contrasts = pd.read_csv(R / "behavioral_contrasts.csv")
        r = contrasts.iloc[2]
        d = pd.read_csv(R / "listener_deltas.csv")
        ss = json.loads((R / "robustness.json").read_text())
        page(
            1,
            "Measured results  /  Ratings",
            "Same recording, different clarity",
            "Can a model predict how much clearer a listener finds a repeated passage of degraded speech?",
        )
        line(38, 131, 536, 87, c=fog)
        for x, val, label, sub in [
            (51, summary.loc["main", "gain"], "Primed group", "25 listeners"),
            (218, summary.loc["control", "gain"], "Repetition group", "12 listeners"),
            (
                392,
                r.estimate,
                "Difference in gain",
                f"95% CI  {r.ci_low:.2f} to {r.ci_high:.2f}",
            ),
        ]:
            txt(x, 142, label, 9.2, grey, True)
            txt(x, 158, f"+{val:.2f}", 21, teal, True)
            txt(x, 190, sub, 9.1, grey)
        txt(38, 236, "Change in perceived clarity for each listener", 12.5, ink, True)
        txt(
            38,
            257,
            "Each dot is one person’s mean across 36 passages. Bars show 95% listener bootstrap intervals.",
            9,
            grey,
        )
        ax = axes(144, 286, 391, 115)
        for j, (g, col) in enumerate([("main", teal), ("control", blue)]):
            s = d[d.group == g].gain.values
            yy = 1 - j
            ax.scatter(
                s,
                yy + np.random.default_rng(j).uniform(-0.16, 0.16, len(s)),
                s=24,
                color=col,
                alpha=0.64,
                linewidths=0,
                zorder=3,
            )
            rr = contrasts.iloc[j]
            ax.plot([rr.ci_low, rr.ci_high], [yy - 0.32] * 2, c=ink, lw=2)
            ax.scatter(rr.estimate, yy - 0.32, c=ink, marker="D", s=23)
        ax.set_yticks([1, 0], ["Primed", "Repetition"])
        ax.set_ylim(-0.53, 1.4)
        ax.set_xlim(min(-0.3, d.gain.min() - 0.1), max(3.5, d.gain.max() + 0.15))
        ax.axvline(0, ls="--", lw=0.8, c=grey)
        ax.grid(axis="x", c=light)
        ax.set_axisbelow(True)
        ax.set_xlabel(
            "Second rating minus first rating  (points)", color=grey, fontsize=8.5
        )
        txt(38, 450, "What changed between presentations?", 12, ink, True)
        txt(
            38,
            473,
            "The primed group heard clear speech between two degraded presentations. The control group\nheard the clear passage after both ratings. Ratings ran from 0 to 5. The same degraded audio\nwas used for both presentations. The analysis includes 1,332 paired observations.",
            9.7,
        )
        table(
            541,
            [
                (46, "Protocol"),
                (244, "Pairs"),
                (335, "First"),
                (432, "Second"),
                (558, "Rated higher"),
            ],
            [
                [
                    label,
                    int(s.pairs),
                    f"{s.before:.3f}",
                    f"{s.after:.3f}",
                    f"{s.up:.1%}",
                ]
                for label, s in [
                    ("Primed", summary.loc["main"]),
                    ("Repetition", summary.loc["control"]),
                ]
            ],
        )
        txt(
            38,
            620,
            f"The between-group gain contrast gave Welch t = {r.t:.2f} with {r.df:.2f} degrees of freedom. A two-sided\nstudentized permutation test with 49,999 draws gave p = {r.p_resample:.5f}. Hedges’ g was {r.effect:.2f}. Resampling\nlisteners and shared passages gave a 95% interval from {r.cross_low:.2f} to {r.cross_high:.2f} points.",
            9.3,
        )
        callout(
            682,
            "What this establishes",
            "The ratings reproduce the published group difference. The new research question concerns\nprediction for individual listeners and passages. That requires raw brain recordings.",
            58,
        )
        end(pdf)
        page(
            2,
            "Measured results  /  Prediction",
            "How hard is the prediction task?",
            "Each main-group test pair comes from a listener and a nine-passage block withheld from training.",
        )
        m = pd.read_csv(R / "baseline_metrics.csv")
        m = m.query("group=='main' and split=='cross'").set_index("model")
        names = [
            ("grand_mean", "Pooled mean, both groups"),
            ("protocol_mean", "Main-group mean"),
            ("protocol_median", "Main-group median"),
            ("order", "Passage number"),
            ("speech", "Acoustic features"),
            ("first_rating", "First rating available"),
            ("speech_first", "First rating + acoustics"),
        ]
        table(
            142,
            [
                (46, "Predictor"),
                (294, "MAE"),
                (388, "RMSE"),
                (558, "95% interval for MAE"),
            ],
            [
                [
                    label,
                    f"{m.loc[k].mae:.3f}",
                    f"{m.loc[k].rmse:.3f}",
                    f"{m.loc[k].mae_lo:.3f} to {m.loc[k].mae_hi:.3f}",
                ]
                for k, label in names
            ],
            23,
        )
        txt(
            38,
            336,
            "MAE is mean absolute error in rating points. RMSE is root mean squared error. Lower is better.\nIntervals resample listeners and passages jointly and condition on the fitted predictions.",
            9.1,
            grey,
        )
        txt(38, 382, "Audio alone added little information", 12, ink, True)
        txt(
            38,
            405,
            "The audio model used spectral energy, envelope modulation and onset statistics from each\ndegraded recording. Its error exceeded the main-group mean by 0.003 points. The paired 95%\ninterval for the reduction in error ranged from −0.011 to +0.006. The median was stronger.",
            9.7,
        )
        txt(
            38,
            460,
            "The first rating is part of the target difference. Including it can exploit the scale limits and\nregression to the mean. Compare models with the same access to this information.",
            9.7,
        )
        txt(38, 510, "What the released neural summaries can tell us", 12, ink, True)
        z = pd.read_csv(R / "peak_contrasts.csv").iloc[0]
        txt(
            38,
            534,
            f"We averaged left and right temporal response function (TRF) peaks before subtracting the first\npresentation from the second. Only the early envelope peak showed a group difference after\nHolm correction across eight tests (difference {z.difference:.3f} in file units, adjusted p = {z.holm8:.5f}). No peak\ncorrelation with individual gain survived a separate eight-test correction in the primed group.",
            9.5,
        )
        p = (
            pd.read_csv(R / "peak_loo_metrics.csv")
            .query("sample=='both'")
            .set_index("model")
        )
        txt(
            38,
            608,
            f"For mean gain in 37 held-out listeners, leave-one-listener-out MAE was {p.loc['protocol_mean'].mae:.3f} for the protocol\nmean and {p.loc['group_and_peaks'].mae:.3f} for a ridge model using protocol and eight peak changes. These are one-row-\nper-listener results. The trial-level results in the table use a different target.",
            9.4,
        )
        callout(
            682,
            "Publication risk",
            "Assigning a listener’s peak summary to 36 trials would mix information across train and test\npassages. All trial-level neural models in this project require the original time series.",
            58,
        )
        end(pdf)
        page(
            3,
            "Method development  /  Simulation",
            "A control penalty for paired recordings",
            "Proposed estimator for a continuous change score. See results/ANSWERS.md for the MEG evaluation.",
        )
        txt(38, 135, "What the estimator learns", 12, ink, True)
        txt(38, 157, "1", 11, teal, True)
        txt(
            59,
            157,
            "For each layer, compare the two degraded presentations of the same passage. Use their\nembedding difference and its interaction with the pair’s midpoint as predictors.",
            9.5,
        )
        txt(38, 202, "2", 11, teal, True)
        txt(
            59,
            202,
            "Use training controls to penalize predictions that vary across repeated presentations in\nways their observed rating gains do not explain. Keep the direction aligned with control gain.",
            9.5,
        )
        txt(38, 247, "3", 11, teal, True)
        txt(
            59,
            247,
            "Within each training group, subtract listener and passage effects from ratings. Weight layers\nby how well their kernels align with the remaining variation. Fit a ridge predictor.",
            9.5,
        )
        txt(38, 292, "4", 11, teal, True)
        txt(
            59,
            292,
            "Compare the result with a version that omits the penalty but keeps the same training data.\nEvaluate a second version that does not use study group at prediction time.",
            9.5,
        )
        line(38, 338, 536)
        txt(38, 356, "Synthetic stress test", 12.5, orange, True)
        txt(
            38,
            380,
            "Each scenario used 30 independent seeds, artificial features and generated ratings. The same\nseeds paired the methods. The improvement column gives MAE without minus MAE with the\ncontrol penalty. Positive values favor the penalty.",
            9.5,
        )
        mm = pd.read_csv(S / "simulated_metrics.csv").pivot(
            index="scenario", columns="model", values="mean"
        )
        aa = pd.read_csv(S / "simulated_ablations.csv").set_index("scenario")
        names = [
            ("independent", "Independent nuisance"),
            ("stable_association", "Stable association"),
            ("reversed_association", "Reversed association"),
            ("no_signal", "No stable signal"),
        ]
        table(
            447,
            [
                (46, "Simulated scenario"),
                (255, "With"),
                (333, "Without"),
                (434, "Improvement"),
                (559, "95% interval"),
            ],
            [
                [
                    label,
                    f"{mm.loc[k].paired_control:.3f}",
                    f"{mm.loc[k].no_control:.3f}",
                    f"{aa.loc[k].control_penalty_reduction:+.3f}",
                    f"{aa.loc[k].low:+.3f} to {aa.loc[k].high:+.3f}",
                ]
                for k, label in names
            ],
            22,
        )
        txt(
            38,
            575,
            "The penalty helped when an association present during training reversed in the test set. It hurt\nwhen the same association persisted and when nuisance features were independent. The\nno-signal comparison was inconclusive. Intervals resample the 30 paired simulation seeds.",
            9.4,
        )
        txt(
            38,
            635,
            "The simulation tests a mechanism under chosen assumptions. It supplies no estimate of UBM\nperformance on human MEG. The proposed combination still needs a prior-art review.",
            9.4,
            grey,
        )
        callout(
            682,
            "What would support the method?",
            "Look for a reduction in error against plain layer averaging, the matched penalty ablation, the\ntraining median and strong neural probes on data from new listeners and passages.",
            58,
        )
        end(pdf)
        page(
            4,
            "Evidence map  /  HPC protocol",
            "What the cluster run tested",
            "The included code produces predictions, scores, uncertainty intervals, figures and a results archive.",
        )
        questions = [
            (
                "01   Can the recordings predict perceived clarity?",
                "Estimate each rating and their difference. Compare trained Base with random weights,\nBrainOmni, sensor features, acoustic response models, CNNs and a scratch Transformer.",
            ),
            (
                "02   Which representations transfer?",
                "Probe each of 12 Base layers separately. Select a layer using the inner holdout and report\nits outer error alongside all layer scores with multiplicity adjustment.",
            ),
            (
                "03   Can the model distinguish priming from repetition?",
                "Compare observed and predicted group differences while hiding protocol at inference.\nGroup membership, presentation order and elapsed time remain potential confounds.",
            ),
            (
                "04   Does the result hold for new listeners and passages?",
                "Run 5 listener folds, 4 contiguous passage folds and their 20 intersections. In the strict\nsplit, omit the union of held-out rows and columns from training.",
            ),
            (
                "05   Does scaling improve prediction?",
                "Compare frozen XTiny, Tiny, Small and Base with the same final-layer readout. Report all\nsix size contrasts. This is a comparison of released checkpoints.",
            ),
        ]
        for j, (title, desc) in enumerate(questions):
            y = 132 + 67 * j
            txt(38, y, title, 10.3, teal, True)
            txt(38, y + 19, desc, 9.35)
        line(38, 466, 536)
        txt(38, 481, "Sample audit and scope", 12, ink, True)
        txt(
            38,
            505,
            f"The workbooks contain 27 main and 12 control listeners. Released peak files and notebook\nlists support a 25 + 12 matched cohort. The paper also mentions two exclusions. Their precise\nidentity needs confirmation. Including all 27 gives a between-group gap of {contrasts.iloc[5].estimate:.2f} points. Across\nall 300 ways of omitting two of the matched 25, the gap ranges from {ss['min_gap']:.2f} to {ss['max_gap']:.2f} points.",
            9.35,
        )
        txt(
            38,
            574,
            f"Resampling six consecutive blocks of six passages with listeners gave a 95% interval of\n{ss['block_boot_low']:.2f} to {ss['block_boot_high']:.2f} points. One story cannot establish transfer to another story or recording site.",
            9.35,
        )
        txt(
            38,
            619,
            "Before any submission, verify raw event alignment, sensor quality, exclusions, pretraining\noverlap and novelty. Prediction intervals and tests condition on fitted models. Training folds\noverlap, so inference on predictions is exploratory.",
            9.35,
            grey,
        )
        txt(38, 677, "Sources and reproducibility", 10, ink, True)
        txt(
            38,
            697,
            "Karunathilake, Kulasingham & Simon (2023), PNAS. doi.org/10.1073/pnas.2309166120\nDryad dataset and code. doi.org/10.5061/dryad.sbcc2frd6    •    github.com/facebookresearch/universal-brain\nModel specifications, licensing, statistical methods and commands are in the accompanying code package.",
            8,
            grey,
        )
        end(pdf)


if __name__ == "__main__":
    emit(
        Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "Clarity-Research-Brief.pdf"
    )
