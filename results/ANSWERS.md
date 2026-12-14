# MEG evaluation



Lower mean absolute error (MAE) is better. The primary endpoint is gain in the main group on unseen listeners AND passages.



## Proposed estimator

paired_control versus base_delta gave an MAE reduction of +0.000 points (crossed 95% interval -0.022 to +0.022, family Holm p = 1).

paired_control versus protocol_median gave an MAE reduction of -0.067 points (crossed 95% interval -0.121 to -0.015, family Holm p = 0.08736).

paired_control versus no_control gave an MAE reduction of -0.004 points (crossed 95% interval -0.017 to +0.006, family Holm p = 1).

paired_plus_first versus first_rating gave an MAE reduction of -0.014 points (crossed 95% interval -0.046 to +0.014, family Holm p = 0.3572).



## RQ1. Can neural features predict clarity?

base_delta versus protocol_mean gave an MAE reduction of -0.021 points (crossed 95% interval -0.048 to +0.001, family Holm p = 0.0681).

base_delta versus random_delta gave an MAE reduction of -0.008 points (crossed 95% interval -0.045 to +0.024, family Holm p = 1).

rating_first versus rating_null_first gave an MAE reduction of -0.044 points (crossed 95% interval -0.102 to +0.007, family Holm p = 0.0859).

rating_second versus rating_null_second gave an MAE reduction of -0.085 points (crossed 95% interval -0.156 to -0.015, family Holm p = 0.04156).

The proposed model has a correlation of -0.022 after removing listener and passage means for scoring.



## RQ2. Where does the information appear?

The lowest observed Base layer MAE was 0.923 at layer_06. The validation-selected layer policy achieved 0.931. Selection on the outer table is descriptive. See the layers family for corrected contrasts.



## RQ3. Does the model recover the difference between study groups?

Observed gain differed by +1.282. When group was withheld at inference, the proposed model predicted a difference of +0.051 and the Base probe predicted +0.107.

This comparison is vulnerable to recording cohort, timing and order differences. It cannot isolate the causal effect of priming.



## RQ4. How well does the method transfer?

Proposed MAE was 0.919 for held-out listeners, 0.891 for held-out passages and 0.935 for both.



## RQ5. Does a larger encoder help?

XTiny, Tiny, Small and Base MAE values were 0.933, 0.928, 0.931, 0.935.

base_delta versus xtiny_delta gave an MAE reduction of -0.003 points (crossed 95% interval -0.030 to +0.022, family Holm p = 1).



## Interpretation limits

Sign flips and crossed bootstrap intervals condition on fitted predictions. Training sets overlap. Treat model p-values as exploratory and inspect holm_all. A negative reduction favors the reference. Review QC, ablations, the shifted-label sanity check, missing head frames and pretraining overlap before making claims.
