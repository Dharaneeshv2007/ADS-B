# ADS-B Unsupervised Model Evaluation

No independent ground-truth anomaly labels were present. Precision, recall, F1, confusion matrix, ROC-AUC, and PR-AUC are therefore not calculated.
The existing prediction CSVs contain prior model outputs and are not used as labels or training targets.
Validation is later in time than training and has no aircraft IDs in common with training. The resulting validation subset is limited to aircraft first observed after the cutoff.
Flag rates, score distributions, and top-5% Jaccard overlap are unsupervised diagnostics, not estimates of accuracy or operational value.
No algorithm was auto-selected from these diagnostics. The saved model is the explicitly configured Isolation Forest baseline.

## Split

- Cutoff: `2022-09-12 19:59:44.400000`
- Training: 15771 rows, 4094 aircraft
- Validation: 1147 rows, 852 disjoint aircraft
- Excluded from split evaluation: 2796

## Model Comparison

| Features | Algorithm | Parameter | Validation flag rate | Mean anomaly score | Top-5% Jaccard vs saved baseline |
|---|---|---:|---:|---:|---:|
| core_7 | IsolationForest | contamination=0.01 | 0.0044 | -0.10786 | 0.1373 |
| core_7 | IsolationForest | contamination=0.025 | 0.0235 | -0.07905 | 0.1373 |
| core_7 | IsolationForest | contamination=0.05 | 0.0645 | -0.05386 | 0.1373 |
| core_7 | IsolationForest | contamination=0.1 | 0.1473 | -0.02931 | 0.1373 |
| core_7 | LocalOutlierFactor | contamination=0.01 | 0.0070 | -1.05596 | 0.0642 |
| core_7 | LocalOutlierFactor | contamination=0.05 | 0.0514 | -0.38339 | 0.0642 |
| core_7 | LocalOutlierFactor | contamination=0.1 | 0.1221 | -0.20396 | 0.0642 |
| core_7 | OneClassSVM | nu=0.01 | 0.0070 | -0.99704 | 0.0741 |
| core_7 | OneClassSVM | nu=0.05 | 0.0384 | -8.60753 | 0.1048 |
| core_7 | OneClassSVM | nu=0.1 | 0.1011 | -17.32902 | 0.1373 |
| position_state | IsolationForest | contamination=0.01 | 0.0078 | -0.10416 | 0.1048 |
| position_state | IsolationForest | contamination=0.025 | 0.0235 | -0.07451 | 0.1048 |
| position_state | IsolationForest | contamination=0.05 | 0.0567 | -0.05423 | 0.1048 |
| position_state | IsolationForest | contamination=0.1 | 0.1395 | -0.03478 | 0.1048 |
| position_state | LocalOutlierFactor | contamination=0.01 | 0.0087 | 2635612.22614 | 0.0642 |
| position_state | LocalOutlierFactor | contamination=0.05 | 0.0671 | 2635613.05643 | 0.0642 |
| position_state | LocalOutlierFactor | contamination=0.1 | 0.1421 | 2635613.25292 | 0.0642 |
| position_state | OneClassSVM | nu=0.01 | 0.0113 | -0.89864 | 0.0642 |
| position_state | OneClassSVM | nu=0.05 | 0.0523 | -8.69500 | 0.0943 |
| position_state | OneClassSVM | nu=0.1 | 0.1203 | -18.87997 | 0.1373 |
| relative_position_state | IsolationForest | contamination=0.01 | 0.0061 | -0.07973 | 0.0841 |
| relative_position_state | IsolationForest | contamination=0.025 | 0.0244 | -0.05583 | 0.0841 |
| relative_position_state | IsolationForest | contamination=0.05 | 0.0523 | -0.03976 | 0.0841 |
| relative_position_state | IsolationForest | contamination=0.1 | 0.1247 | -0.02732 | 0.0841 |
| relative_position_state | LocalOutlierFactor | contamination=0.01 | 0.0087 | -0.98495 | 0.0642 |
| relative_position_state | LocalOutlierFactor | contamination=0.05 | 0.0593 | -0.35691 | 0.0642 |
| relative_position_state | LocalOutlierFactor | contamination=0.1 | 0.1378 | -0.18321 | 0.0642 |
| relative_position_state | OneClassSVM | nu=0.01 | 0.0070 | -1.77225 | 0.0741 |
| relative_position_state | OneClassSVM | nu=0.05 | 0.0392 | -10.54046 | 0.0841 |
| relative_position_state | OneClassSVM | nu=0.1 | 0.0924 | -20.10116 | 0.1048 |
| context | IsolationForest | contamination=0.01 | 0.0070 | -0.11672 | 0.2473 |
| context | IsolationForest | contamination=0.025 | 0.0253 | -0.09187 | 0.2473 |
| context | IsolationForest | contamination=0.05 | 0.0480 | -0.07077 | 0.2473 |
| context | IsolationForest | contamination=0.1 | 0.1221 | -0.04799 | 0.2473 |
| context | LocalOutlierFactor | contamination=0.01 | 0.0061 | -0.78495 | 0.0545 |
| context | LocalOutlierFactor | contamination=0.05 | 0.0514 | -0.35716 | 0.0545 |
| context | LocalOutlierFactor | contamination=0.1 | 0.1168 | -0.20423 | 0.0545 |
| context | OneClassSVM | nu=0.01 | 0.0122 | -0.83247 | 0.1485 |
| context | OneClassSVM | nu=0.05 | 0.0427 | -6.89885 | 0.2083 |
| context | OneClassSVM | nu=0.1 | 0.0915 | -14.80904 | 0.2473 |
| trajectory | IsolationForest | contamination=0.01 | 0.0017 | -0.15208 | 1.0000 |
| trajectory | IsolationForest | contamination=0.025 | 0.0096 | -0.12041 | 1.0000 |
| trajectory | IsolationForest | contamination=0.05 | 0.0235 | -0.09486 | 1.0000 |
| trajectory | IsolationForest | contamination=0.1 | 0.0567 | -0.06826 | 1.0000 |
| trajectory | LocalOutlierFactor | contamination=0.01 | 0.0061 | -1.34694 | 0.2211 |
| trajectory | LocalOutlierFactor | contamination=0.05 | 0.0349 | -0.53776 | 0.2211 |
| trajectory | LocalOutlierFactor | contamination=0.1 | 0.0863 | -0.29604 | 0.2211 |
| trajectory | OneClassSVM | nu=0.01 | 0.0087 | -0.77304 | 0.3034 |
| trajectory | OneClassSVM | nu=0.05 | 0.0253 | -13.13086 | 0.5467 |
| trajectory | OneClassSVM | nu=0.1 | 0.0541 | -33.20404 | 0.5467 |
