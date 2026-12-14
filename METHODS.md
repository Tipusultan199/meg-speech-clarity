# Estimator and evaluation protocol

## Prediction target and scope

Let $i=(s,p)$ index a listener and passage. Let $r_{i0},r_{i1}$ be the two reported clarity ratings on the integer scale 0 through 5. The primary target is $y_i=r_{i1}-r_{i0}$. The primary score is mean absolute error in rating points among primed listeners on the joint listener-and-passage holdout. Each listener contributes 36 predictions. Lower error is better.

This is retrospective prediction from **both degraded presentations**. Predicting before the second presentation is a separate task. The estimator never receives the clean presentation. Its primary version uses protocol membership to remove training group means and restore the appropriate intercept. Model names ending in blind omit protocol at inference. They can still learn from the two groups in training. Only the explicitly marked first-rating baselines and paired_plus_first read a held-out rating. The outcomes are subjective and ordinal. Treating their differences as numeric assumes equal spacing. The analysis of strictly increased ratings provides an ordinal sensitivity check.

## Data and feature contracts

| Input | Shape and convention |
|---|---|
| FIF | 157 primary sensors × native samples, 1,000 Hz, MNE SI values. Reference sensors excluded |
| Degraded epoch | First 17 seconds isolated before processing. Retain seconds 1 through 17, end exclusive |
| UBM | Two 8 s windows × 157 channels × 1,600 samples at 200 Hz. Geometry is 2 × 157 × 8 |
| BrainOmni | Two 8 s windows × 157 channels × 2,048 samples at 256 Hz |
| Saved Base | 36 passages × 2 presentations × 12 layers × 768 hidden units per person |
| Saved scratch input | 36 × 2 × 157 × 800 at 50 Hz |
| Trial TRF | 2 audio features × 26 lags × 157 sensors, flattened to 8,164 values per presentation |
| Neural peak summaries | 37 listeners × 3 conditions × 2 hemispheres × 4 features, with two peak columns |

The code checks 36 ordered triplets. The main order is 164, 165, 166. The control order is 164, 166, 165. Trigger identity follows the released experiment code and control chronology follows the paper. It subtracts raw.first_samp, validates 17-second spacing and pairs occurrences of codes 164 and 166 by number. The archive contains 48 clean and 48 degraded files, 44.1 kHz mono PCM16. Both degraded presentations use the same numbered vocoded file, following the released counter convention. Only passages 1–36 are scored. Audio lengths range from 17.5 to 26.5 seconds. No playback log or measured acoustic delay was supplied. Review event-to-audio timing before interpreting lag-dependent results. An unexpected control code sequence requires verification with experiment records.

The extracted-folder importer reads recordings in place. It expects one continuous task FIF per listener, possibly in standard linked splits, with an R-number in the path. It excludes empty-room and auxiliary files. It accepts an unambiguous digital trigger stream, matching numeric annotations, or eight binary lines with exactly the expected code sequence. It deliberately stops on missing IDs, ambiguous event sequences, changed channel order, non-finite signals, epochs annotated bad, or over 10% bad/flat head sensors. The matched sample passed the raw-file audit with two linked FIF files per listener. The 37 recordings all had one common sensor order, a device-to-head transform and 36 valid pairs on STI 014.

Filtering runs on the **time axis only**, separately for each source epoch. Each filtered epoch uses a fourth-order forward-backward Butterworth bandpass and 50/60 Hz notches, followed by polyphase resampling. UBM uses 0.1–75 Hz, per-channel median and interquartile range scaling and clipping at ±20. BrainOmni uses 0.1–96 Hz in SI units before its own normalization. The first second is discarded. Both windows are pooled after encoding. Temporal edges and prior auditory responses may still matter. Isolated IIR filtering and local scaling differ from a continuous-recording FIR pipeline. No ICA, Maxwell filtering or source localization is claimed. Bad or flat sensors are zero-filled and counted. Report this choice and inspect signal diagnostics.

UBM positions are device coordinates mapped to head space then to the fsaverage MNI305 frame in metres. Directions are rotated without translation. The remaining fields encode MNE mag/grad type. If the device-to-head transform is absent, the first six fields are zero and the participant is flagged. BrainOmni uses scanner geometry and the wrapper’s KIT axial-gradiometer handling. Retain the distinction between a missing transform and a measured transform. The extractor verifies every final-layer pooled value against the public forward pass after removing register tokens. All checkpoints are frozen. The control with random weights uses the Base architecture, seed 17491.

### Execution on two GPUs

Each worker independently loaded the same pinned checkpoints. On PyTorch 2.10.0 with CUDA, loading the cuDNN RNN module can hide the precision object of the same name. The local BrainOmni context retrieves the original object from the cuDNN class, sets convolution, RNN and matrix multiplication to IEEE float32 with autocast disabled, and restores all three settings on exit. No checkpoint values change. The tests compare the last pooled UBM layer with its public forward pass, and check packed versus single-window outputs on XTiny.

Listeners were divided within each protocol for feature extraction. The two independent workers each had the full feature set available for model fitting. They shared the set of outer folds by index while preserving the original fold names and inner splits. The two machines provide parallel computation. They do not constitute two independent experimental replicates.

## Proposed learning rule

Call the method **control-regularized paired kernel regression**. This is a research proposal. Its components have prior literature and priority for their combination needs review.

For layer $l$, form difference $d_i=z_{i1}-z_{i0}$ and midpoint $m_i=(z_{i1}+z_{i0})/2$. Standardize each feature using training rows. Drop constant dimensions by setting them to zero. Center kernel matrices with training means and let $\mathcal N$ also scale by the mean training diagonal. Let $D_l$ and $M_l$ be the resulting normalized linear kernels. Use the Schur product

$$K_l=\mathcal N\left(D_l\odot(\mathbf 1\mathbf 1^\top+M_l)\right).$$

This includes changes and their interactions with context. Let $C$ select **training controls only**. Define $Z=[\mathbf 1,y_C]$ and $H=I-ZZ^+$, where $+$ denotes a pseudoinverse. For $\lambda=1$ use

$$\tilde K_l=\mathcal N\left(K_l-K_{l,:,C}H(HK_{l,C,C}H+\lambda I)^{-1}HK_{l,C,:}\right).$$

The control projection removes the intercept and observed gain direction from the penalty. It suppresses variation in control predictions that is orthogonal to those two directions. This may also suppress useful variation. The ablation no_control removes this penalty while keeping all training examples. The no_gain_protection ablation projects out only the intercept.

**Why this is a valid kernel.** Before the last normalization write $K_l=\Phi\Phi^\top$. The matrix inversion lemma gives the transformed kernel as

$$\Phi(I+\lambda^{-1}\Phi_C^\top H\Phi_C)^{-1}\Phi^\top.$$

Since $H$ is a symmetric projection, the middle factor is positive definite. The transform is positive semidefinite. Its feature metric corresponds to a parameter penalty proportional to $\|H\Phi_Cw\|^2$. The normalization rescales this metric. Tests check primal–dual equality and positive semidefiniteness. The construction is supervised, so all label-dependent operations are recomputed inside the validation split and again on the outer training set.

Within each protocol, remove listener and passage main effects in the complete training rectangle, $u_{sp}=y_{sp}-\bar y_{s\cdot}-\bar y_{g,p}+\bar y_g$. For training block $T$, use

$$a_l=\frac{u^\top\tilde K_{l,T,T}u}{\|\tilde K_{l,T,T}\|_F\|u\|^2+10^{-15}},\qquad w_l=\frac{(\max(a_l,0)+10^{-6})^2}{\sum_j(\max(a_j,0)+10^{-6})^2}.$$

The final kernel is the nonnegative weighted sum of the layer kernels. The residual $u$ selects layer weights only. The primary ridge readout fits gains after subtracting protocol means, with a centered intercept and the corresponding mean restored at prediction. The blind readout fits raw gain with a pooled training intercept. Predictions are clipped to the feasible range. Setting the context term to zero, using uniform weights, retaining only the last layer, using ordinary centered gains for alignment and averaging linear layer kernels give additional ablations.

## Splitting, baselines and model selection

- Five deterministic listener folds are balanced by protocol. Four contiguous blocks hold out nine passages each. For joint testing, train on listeners and passages outside both held-out sets. Score only their intersection. Omit the other two quadrants. Every pair has one prediction per protocol. Listener-only and passage-only splits are secondary.
- Select ridge strength from 0.1, 1, 10 and 100 by main-group validation MAE on one deterministic inner holdout matched to the outer split type. The same split chooses Base layer and scratch training duration. Refit on outer training data. One inner holdout is cheaper and more variable than full nested averaging. Save all validation losses and fold row indices.
- Fixed reference models include zero, pooled mean, protocol mean and median, seen-passage or seen-listener means with fallback, scalar passage order and 24 speech features. The latter combine 16 frequency bands, four modulation bands and four envelope/onset statistics. These ridge references use training standardization and alpha equal to training sample count within the fitted pool. The initial rating provides privileged information. Report it separately.
- Neural references use 100 ms sensor averages, per-sensor log band power, single-epoch sensor TRFs, QC summaries, random Base, pretrained UBM and BrainOmni probes. Delta, concatenation, single-stage and radial-basis comparisons are included where specified in learn.py. Each TRF fits 1–10 Hz sensor responses against lagged RMS envelope and positive first differences at 50 Hz over 0–500 ms. Its internal ridge penalty is 100. This baseline is distinct from the source-localized, multi-feature TRFs of the original study.
- Scratch learners share a 48-channel temporal front end and a paired readout. The CNN uses two further convolutions. The Transformer has two layers, four attention heads, width 48 and feed-forward width 96. Both use AdamW, learning rate 0.001, weight decay 0.01, batch size 32, smooth L1, gradient norm cap 1, and up to 18 epochs. Average predictions over three seeds 17491–17493. Save seed-specific scores. These models receive 50 Hz signals while frozen models use their own sampling requirements.
- A circular shift of training gains within listener breaks trial alignment and preserves listener means. The shifted model refits all supervised transforms. The QC-only model tests whether signal quality is predictive. Inspect both before attributing performance to perception. A single shifted fit is a diagnostic, not a permutation null distribution.

## Statistical analysis

For observed ratings, use participant means. Within-group sign flips and the studentized between-group permutation test use 49,999 draws, two-sided statistics and the add-one correction. Report paired standardized change, Hedges’ g for the group contrast, parametric t tests and 19,999 percentile bootstrap replicates. The primary interval resamples people within protocol and holds passages fixed. Secondary intervals resample the same passages in both protocols or sample six contiguous six-passage blocks. Also analyze all rating sheets and every omission of two matched main listeners. The two groups are independent cohorts. A between-group association alone cannot identify the cause.

Average peak values across hemispheres first. Report eight pre-to-post difference contrasts and eight main-group Spearman associations, with Holm corrections separately. Listener-mean prediction uses leave-one-listener-out training with standardized aggregate peak changes and fixed alpha 10. Do not interpret the pooled leave-one-out correlation of a constant reference. Its changing fold intercept can induce a negative correlation. Compare prediction errors.

For model comparisons use paired absolute errors. Resample whole listeners and passages independently with 9,999 crossed bootstrap draws. Sign flips use per-listener mean differences. Report both within-family and global Holm corrections, standardized paired differences and listener win fractions. Secondary endpoints include RMSE, bias, R squared, correlation and correlation after removing additive listener and passage effects for scoring only. Overlapping fitted folds induce dependence. The intervals and sign-flip probabilities are exploratory and conditional on fitted predictions. The story and cohort are fixed. Do not call this external validation.

The simulation varies the relation between latent gain and nuisance dimensions under stable, reversed, independent and null scenarios. Three simulated layers contain 16 features each. Training, validation and test panels have independent people and passages. Each scenario uses 30 paired seeds. Bootstrap the seeds and adjust four sign-flip tests with Holm. The scenarios are designed examples, not estimates of any real MEG domain shift.
