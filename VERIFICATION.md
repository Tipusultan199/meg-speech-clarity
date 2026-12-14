# Verification record

## Executed with the supplied study files

| Check | Outcome |
|---|---|
| ZIP identities | Codes.zip, behavioral.zip and stimuli.zip matched the published SHA-256 digests |
| Rating integrity | 39 sheets × 36 ordered pairs, integer scale 0–5. The Q2 response was excluded |
| Matched sample | 25 main and 12 control IDs, each with 36 paired ratings and 24 released TRF rows |
| Audio | 96 mono WAVs at 44.1 kHz, 48 clean/degraded pairs, matched durations, first 36 degraded files used |
| Strict holdout | Each of 1,332 rows scored once in 20 joint folds. No listener or passage shared across train and test in any joint fold |
| Reproducibility | Recomputed human result tables under a second isolated Python environment. Byte comparison passed for the 11 observed output files |
| Sensitivity | Verified all 300 possible leave-two-out sets of the 25 matched main listeners |

## Unit tests and synthetic checks

- The 22 pytest checks in the tests directory passed in isolated Python 3.12. They cover real input integrity, grouped holdout membership, temporal axes, trigger chronology, channel independence, raw-file discovery, primal–dual agreement, control residuals, target separation, cache reuse and a small analysis with two neural networks. The console summary is in results/unit_tests.txt.
- Loaded the four pinned UBM checkpoints, an untrained Base and BrainOmni on CPU. Verified final-layer pooling against each UBM forward pass. For XTiny, a window processed alone matched the same window in a batch. See results/encoder_test.json.
- A 157-sensor MNE FIF with synthetic signals, 1 kHz sampling, a nonzero first sample and three digital triggers passed the full pair extractor on CPU. See results/fif_test.json. The input is synthetic even though weights are real.
- A temporary packaging fixture with all 29 fold names and expected row IDs passed the completion gate. Removing one prediction failed the gate. Its artificial outputs are excluded.
- Simulated data, including both favorable and unfavorable cases, are restricted to the simulation folder. The simulation advances no human performance claim.

## Extracted-folder checks

The standard-library scanner matched the complete cohort in a test directory with nested paths and stopped when a participant was removed. Separate tests checked mislabeled groups, zero-byte files, changed files, an artificial 157-channel FIF read in place, altered trigger order and an incomplete event list. The job calculates file hashes from the uploaded recording files for its own audit. They have no matching source-file checksums in the original archive manifest.

## Infrastructure

Python 3.12.16 and PyTorch 2.10.0+cpu were used. All 200 packages in the isolated CPU environment passed uv pip check. A CUDA 12.6 dependency dry run resolved 218 packages. The original ZIP edition’s verification branch ran locally with the installed isolated environment and local weights. The missing-recording branch stopped with status 2. The Meta package files matched their upstream Git blob hashes.

## December 14, 2026 cluster checks

| Observed check | Outcome |
|---|---|
| GPU sessions | Two compute nodes, one H100 NVL and eight CPU cores apiece. PyTorch 2.10.0+cu126 and Python 3.12.12 |
| Environment | Dependency check passed for 218 packages. All pinned checkpoint files passed SHA-256 verification |
| Inventory | 37 matched listeners and 74 task FIF pieces. Two other IDs fell outside the prespecified matched sample |
| File integrity | The readers followed the split links, read final samples and computed local hashes. The 19- and 18-listener audit receipts merged successfully |
| Trigger stream | All 37 recordings had STI 014 at 1,000 Hz, 157 primary sensors in identical order and a device-to-head transform |
| Pairing | 1,332 listener–passage pairs. All 36 expected triplets per person passed the group-specific order and spacing checks |
| GPU smoke tests | Both workers loaded four UBM sizes, random Base and BrainOmni. Both produced matching test metadata on a synthetic signal |
| Reproducibility | All 22 tests passed on the coordinating GPU node and in the isolated CPU environment. Synthetic serial and split predictions matched within tolerance. A missing fold or altered inner split stopped the merge |

The first GPU smoke test exposed a PyTorch precision attribute masked by its RNN submodule. The local adapter in encoders.py preserves the IEEE settings and restores the flags. Both GPUs passed after the correction.

A supplementary plausibility check used the time between the first and second degraded onsets. Subtracting twice the speech duration in the main condition and once in the control condition left at least 5.59 and 3.69 seconds, respectively. Across 36 passages, the correlations between median onset gap and audio duration were 0.8487 and 0.8292. This is a consistency check for the released ordering. It does not measure the exact trigger-to-audio delay or independently establish content identity.

## Interpretation

The cluster records its own validation, predictions and final checks in the run directory. The supplied small-archive tables and synthetic exercises are separate from trial-level performance. The complete run passed the archive checks. The private run archive has SHA-256 9318da248cc966fb90c7dfb0368cb02e98bfd976e8a9b4dd0fa3bd502bdbc1e6. Model development and inference are exploratory. The behavioral group difference replicates prior work. Pretraining overlap and robustness across independent datasets still need review.


## Repository checks

The site-independent version removes the machine names and automatic package setup from the launcher. It also replaces a hard-coded exclusion list in a test with checks on group membership, counts and peak coverage. Reporting uses configurable paths and the private archive builder creates its own source manifest. The model, preprocessing, splits and scoring code match the completed run.

The 22 tests passed again in an isolated workspace using the prepared small inputs. The eight auxiliary human summaries and all three simulation tables reproduced byte for byte. The archive builder passed a separate synthetic fixture. The full MEG extraction and fitting ran on the original two GPU allocations. The portable launcher has been syntax checked only. The code in this repository has not launched another GPU run.

The standalone checker reads aggregate files and compares their contents with the archived review. It recomputes differences and multiplicity corrections. Recalculating individual predictions, confidence intervals and raw sign-flip probabilities requires the restricted run outputs or a fresh analysis.
