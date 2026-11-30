# P4 - Concept drift & streaming: automatic summary

Probability file: `outputs/predictions/baseline_xgb_probs.npy`

## Drift evidence

- F1 change point detected at timestep **43** (rolling-3 mean, drop 0.722: 0.805 -> 0.084).
- PR-AUC change point: **43** (drop 0.735).
- validation_29_34: n=4687, pos=920, PR-AUC=0.9828, F1=0.9535, AP/prevalence=5.01.
- test_35_49: n=16670, pos=1083, PR-AUC=0.7860, F1=0.7580, AP/prevalence=12.10.
- pre_drift_35_42: n=9983, pos=914, PR-AUC=0.9107, F1=0.8670.
- post_drift_43_49: n=6687, pos=169, PR-AUC=0.0428, F1=0.0444.

## Strategy comparison (pooled test 35-49)

| Strategy | Update | F1 | Precision | Recall | F1 pre-drift | F1 post-drift | Retrains | Retrain time (s) |
|---|---|---|---|---|---|---|---|---|
| S1_static | none | 0.7598 | 0.8135 | 0.7128 | 0.8690 | 0.0446 | 0 | 0.0 |
| S2_window5 | batch | 0.8576 | 0.9675 | 0.7701 | 0.9029 | 0.5277 | 15 | 23.9 |
| S3_adwin | batch | 0.8049 | 0.8260 | 0.7849 | 0.8727 | 0.4377 | 2 | 3.1 |
| S4_arf | online | 0.6992 | 0.8199 | 0.6094 | 0.7715 | 0.0000 | 15 | 11.0 |
| S5_threshold | none | 0.7653 | 0.8059 | 0.7285 | 0.8723 | 0.2363 | 0 | 0.0 |

_Retrain time excludes the initial fit on timesteps 1-28; S4 online time is the cumulative `learn_one` time._


## Ablations

| Strategy | Update | F1 | Precision | Recall | F1 pre-drift | F1 post-drift | Retrains | Time (s) |
|---|---|---|---|---|---|---|---|---|
| S2_window3 | batch | 0.8443 | 0.9600 | 0.7535 | 0.9019 | 0.3982 | 15 | 13.0 |
| S2_window10 | batch | 0.8605 | 0.9634 | 0.7775 | 0.9081 | 0.5148 | 15 | 20.4 |
| S2_window5_d1 | batch | 0.8029 | 0.9317 | 0.7054 | 0.8806 | 0.0860 | 15 | 16.7 |
| S2_window5_d2 | batch | 0.7886 | 0.9411 | 0.6787 | 0.8709 | 0.1005 | 15 | 16.7 |
| S3_page_hinkley | batch | 0.7871 | 0.8650 | 0.7221 | 0.8605 | 0.1128 | 1 | 1.3 |
| S3score_adwin | batch | 0.8121 | 0.9551 | 0.7064 | 0.8871 | 0.1196 | 10 | 12.1 |
| S4_hoeffding | online | 0.1268 | 0.0683 | 0.8929 | 0.1678 | 0.0244 | 15 | 0.3 |
| S3_adwin_d1 | batch | 0.7767 | 0.8036 | 0.7516 | 0.8682 | 0.2418 | 1 | 1.1 |
| S3_adwin_d2 | batch | 0.7703 | 0.7961 | 0.7461 | 0.8605 | 0.2418 | 1 | 1.1 |
| S4_arf_d1 | online | 0.6447 | 0.7588 | 0.5605 | 0.7143 | 0.0212 | 15 | 4.4 |
| S4_arf_d2 | online | 0.6298 | 0.7625 | 0.5365 | 0.7092 | 0.0279 | 15 | 4.4 |
| S5_threshold_d2 | none | 0.7747 | 0.8746 | 0.6953 | 0.8740 | 0.0348 | 0 | 0.0 |

## Seed robustness (S2/S3/S4)

| Strategy | Seeds | F1 mean | F1 std | Post-drift F1 mean | Post-drift F1 std |
|---|---|---|---|---|---|
| S2_window5 | 3 | 0.8596 | 0.0033 | 0.5655 | 0.0378 |
| S3_adwin | 3 | 0.7959 | 0.0078 | 0.4282 | 0.0086 |
| S4_arf | 3 | 0.6941 | 0.0302 | 0.0074 | 0.0064 |

## Threshold robustness (S1_static)

| C_FN/C_FP | Window | Threshold | Recall | Cost/labelled | Cost/illicit |
|---|---|---|---|---|---|
| 1 | pre_drift | 0.4897 | 0.8403 | 0.0238 | 0.26 |
| 1 | post_drift | 0.4897 | 0.0355 | 0.0393 | 1.56 |
| 5 | pre_drift | 0.2436 | 0.8720 | 0.0883 | 0.96 |
| 5 | post_drift | 0.2436 | 0.0592 | 0.1597 | 6.32 |
| 10 | pre_drift | 0.2145 | 0.8775 | 0.1473 | 1.61 |
| 10 | post_drift | 0.2145 | 0.0592 | 0.2835 | 11.22 |
| 50 | pre_drift | 0.0453 | 0.9125 | 0.5092 | 5.56 |
| 50 | post_drift | 0.0453 | 0.1716 | 1.1829 | 46.80 |
| 100 | pre_drift | 0.0143 | 0.9442 | 0.6911 | 7.55 |
| 100 | post_drift | 0.0143 | 0.2781 | 2.0482 | 81.04 |