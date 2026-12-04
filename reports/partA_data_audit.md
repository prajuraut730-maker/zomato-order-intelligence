# Part A: Data audit

## Cleaning-step log

| Step | Rows | Missing cells |
|---|---|---|
| raw file | 12,400 | 1,245 |
| 1. remove duplicates | 12,000 | 1,200 |
| 2. standardise strings | 12,000 | 1,440 |
| 3. correct types | 12,000 | 1,440 |
| 4. remove impossible values | 11,960 | 1,437 |
| 5. outlier flag (train 124, test 30 flagged; rows kept) | 11,960 | 1,437 |
| 6. impute (medians + mode from train) | 11,960 | 0 |

## Split and training-only statistics

- Train rows 9,568, test rows 2,392 (80/20, seed 42, stratified on cancelled).
- IQR fences computed on the training set only: -589.0 to 2059.0 INR.
- Outliers flagged: train 124, test 30 (flagged rows are kept).
- Imputation medians (train only): {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}; weather mode (train only): clear.
- The test set was never used to compute any median, mode or fence.
