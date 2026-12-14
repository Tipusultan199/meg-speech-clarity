# Can MEG predict a change in speech clarity?

**A simple median was hard to beat.** When both the listener and the passage were new, the paired MEG model missed the change in rating by **0.935 points** on average. Predicting the median change from the same experimental group in the training set gave **0.868 points**. Lower error is better.

[Five research questions](results/ANSWERS.md) · [Methods](METHODS.md) · [405 scores](results/metrics.csv) · [53 comparisons](results/contrasts.csv) · [Verification](VERIFICATION.md)

## What did the listeners hear?

Listeners rated the same degraded speech passage twice on a scale from 0 to 5. The main group heard a clear version between presentations. The control group heard it after the second presentation. Mean clarity rose by **1.806** and **0.523** points, respectively. Can brain recordings tell us how much one listener's rating changed on a particular passage?

The target is the second rating minus the first. The model uses magnetoencephalography (MEG) from both degraded presentations. This is a retrospective estimate. The primary model receives group membership and neither held-out rating.

## What generalizes?

The study covers **37 listeners × 36 passages = 1,332 pairs**. The primary score covers the 900 pairs in the main group. Training includes eligible listeners in both groups. Each evaluation design produces one out-of-fold prediction per pair.

| Model | New listeners | New passages | Both new |
|---|---:|---:|---:|
| Training median by group | **0.8678** | **0.8678** | **0.8678** |
| Speech features | 0.9160 | 0.9076 | 0.9179 |
| Universal Brain Model Base, last-layer change | 0.9206 | 0.8985 | 0.9352 |
| CNN | 0.9352 | 0.8988 | 0.9421 |
| Transformer | 0.9352 | 0.8707 | 0.9437 |
| Paired kernel with control penalty | 0.9191 | 0.8914 | 0.9350 |
| Same model with shifted training labels | 0.9167 | 0.8918 | 0.9357 |

Values are mean absolute errors (MAE) in rating points. The median wins among these models in every column. Models that can see the first rating have a different input budget. The first-rating baseline reached 0.8362 on the joint holdout. The first rating is itself part of the target.

![Differences from 16 references. The training median has the largest advantage over the proposed model. No primary comparison survives Holm correction.](results/comparison.svg)

Against the median, the signed reduction in MAE was **−0.0672**. The unadjusted 95% crossed bootstrap interval was [−0.1205, −0.0155]. The two-sided listener sign-flip test gave p = 0.00546, rising to 0.08736 after Holm correction across the 16 primary comparisons and 0.26754 across all 53. Intervals and adjusted tests use different procedures. No primary comparison established an improvement at the 0.05 level. This does not establish equivalence.

## How it works

1. **Separate the data.** Five listener folds and four contiguous passage blocks give 20 joint folds plus nine single-axis folds. Joint training excludes every row sharing either held-out axis. The test set is their intersection. A grouped inner holdout selects hyperparameters.
2. **Extract paired features.** Each recording has 157 sensors sampled at 1,000 Hz. Filtering runs along time within each presentation. Per listener, the 50 Hz input has shape [36, 2, 157, 800] in passage, presentation, sensor, sample order. Frozen Base features have shape [36, 2, 12, 768] in passage, presentation, layer, unit order.
3. **Fit a paired kernel.** [The learning rule](learn.py) combines the change in each layer with its midpoint. A penalty estimated on training controls suppresses variation unrelated to their measured gain. Training residuals after listener and passage centering determine layer weights.
4. **Challenge the result.** The model without the penalty scored 0.9311. One within-listener circular shift of training labels scored 0.9357. The proposed model's centered correlation was −0.022 and its R² was −0.079. These checks give little evidence of useful trial-level prediction here. A single label shift is a diagnostic only.

## Check the results without training

These commands use the Python standard library and the aggregate files here. They need no GPU, recordings, network or package setup.

~~~bash
python verify_results.py
python review/page.py results/review.json review.html
~~~

The first command checks table coverage, target matching, all 53 differences, both Holm adjustments and agreement with the saved review. Add the flag <code>--figure</code> to rebuild the chart. The second command creates an offline HTML report with expandable tables. Reproducing the original intervals and checking split membership require private predictions and manifests.

## Repository guide

| Question | Files |
|---|---|
| Where did the data and weights come from? | [Sources and terms](SOURCES.md), [Dryad checksums](inputs/dryad.json), [checkpoint revisions](inputs/checkpoints.json) |
| How were recordings aligned? | [Small input preparation](prepare.py), [recording inventory](folders.py), [MEG preprocessing](meg.py), [encoders](encoders.py) |
| How did training and scoring work? | [Splits](study.py), [model fitting](learn.py), [neural baselines](scratch_models.py), [evaluation](evaluate.py), [statistics](analysis.py) |
| What did the auxiliary analyses show? | [Behavior](results/behavioral_contrasts.csv), [speech and rating baselines](results/baseline_metrics.csv), [TRF peaks](results/peak_contrasts.csv), [group effects without labels](results/blind_protocol_gaps.csv) |
| Where are the controls? | [Ablations and contrasts](results/contrasts.csv), [synthetic experiments](simulation/), [unit tests](tests/), [quality summary](results/review.json) |

<details>
<summary><strong>Reproduce the full study on approved compute resources</strong></summary>

Use a private working copy on shared Linux storage with two allocated GPU workers and a preconfigured Python 3.12 environment. Use PyTorch 2.10.0+cu126, torchvision 0.25.0+cu126 and torchaudio 2.10.0+cu126 with the remaining pins in [requirements-lock.txt](requirements-lock.txt). The portable launcher uses an existing environment. Rank 0 verifies the pinned model files and downloads missing weights from the model hosts. For offline use, stage the files first according to the checkpoint manifest.

1. Obtain the [Dryad release](https://doi.org/10.5061/dryad.sbcc2frd6). Place the three small archives named behavioral.zip, Codes.zip and stimuli.zip in a private directory. Keep the extracted meg_main1, meg_main2 and meg_control folders together in that directory, preserving linked FIF parts.
2. Set <code>DATA_DIR</code> to that directory, <code>PROJECT_ROOT</code> to a private writable workspace and <code>USE_PYTHON</code> to the absolute path of the prepared interpreter. Export identical paths in both shells. The optional <code>WEIGHTS_DIR</code> defaults to the weights folder under the project root.
3. Run the following once from the repository root. Preparation writes local inputs that Git ignores.

~~~bash
"$USE_PYTHON" prepare.py "$DATA_DIR"
bash launch.sh check
"$USE_PYTHON" -m pytest -q tests
~~~

4. In the first and second allocations, respectively, run one command per shell.

~~~bash
CLARITY_RANK=0 bash start.sh
CLARITY_RANK=1 bash start.sh
~~~

Use <code>bash launch.sh status</code> to check progress. Rank 0 verifies coverage and generates the private archive, HTML review and JSON summary. The two workers share one evaluation, with 19 and 18 listeners and 15 and 14 folds. Restart both workers with the same settings to resume checked outputs.

The auxiliary analyses need only the three small archives after preparation.

~~~bash
"$USE_PYTHON" baseline.py --out "$PROJECT_ROOT/observed"
"$USE_PYTHON" simulate.py "$PROJECT_ROOT/simulation"
OBSERVED_DIR="$PROJECT_ROOT/observed" "$USE_PYTHON" report.py "$PROJECT_ROOT/brief.pdf"
~~~

The brief uses the checked-in simulation tables. Synthetic exercises use four scenarios and 30 seeds each. They are separate from all human performance estimates.

</details>

## Boundaries of the evidence

- The results come from one dataset. Overlapping training folds make inference conditional on the fitted models. Exposure during encoder pretraining remains unknown.
- The quality check flagged at least one marked or flat sensor in 2,656 of 2,664 presentations, with at most three of 157 sensors affected per presentation. They were zero-filled. Sensor sensitivity and acoustic latency need further checks.
- Passage order follows the experimental code and trigger sequence. No independent playback log confirms exact audio onset. The two study cohorts can differ in timing and other ways. A group contrast alone cannot establish causality.
- Only code and aggregate results are included. Raw recordings, audio, participant-level inputs and predictions, model weights, run logs and private archives stay outside version control.

Data from [Karunathilake, Kulasingham and Simon (2023)](https://doi.org/10.1073/pnas.2309166120). The [Universal Brain Model](https://github.com/facebookresearch/universal-brain) runtime files retain their [original license](vendor/LICENSE-UBM). This repository describes an exploratory evaluation.
