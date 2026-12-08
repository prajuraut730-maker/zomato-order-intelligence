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

## Task 5: Merge (training set) and pandas tables

Imputed training data left-joined to restaurants.csv and customers.csv (indicators `_merge_restaurant`, `_merge_customer`; no left_only rows).

### Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Share of orders with delivery_time_min above 60, by city

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |
My Interpretation: 
## Task 6: NumPy exercise

Computed with Boolean masks and matrix products, no row loops.

| city | pct_over_60_min_numpy |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

5 by 3 matrix of mean delivery time (city by weather):

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference from the pandas tables: percentage 0.00e+00, matrix 2.84e-14 (both below 1e-6).

## Task 7: Exploratory analysis (training set)

### Skewness before and after log1p transform

| variable | skew_before | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### Three features most correlated with delivery_time_min

(IDs, the target and the outcome columns cancelled and refund_issued excluded.)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

### Data-quality table (counts on the de-duplicated raw file)

| dimension | defect found | affected_rows | fixed by |
|---|---|---|---|
| accuracy | impossible item counts (0) and negative distances (-1) | 40 | step 4 |
| completeness | missing values in 4 columns (1200 cells, incl. 240 text NA) | 1200 | step 2 (NA to missing), imputation |
| consistency | two date formats (DD/MM/YYYY rows) | 2400 | step 3 |
| consistency | city case, spaces and Bangalore spelling | 1438 | step 2 |
| consistency | order value stored as text (INR 1,240) | 1200 | step 3 |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 | 0 | none needed |

## Task 8: Hypothesis tests (alpha = 0.05, imputed training set)

### Test 1: clear vs rain mean delivery time

- Shapiro-Wilk (500 rows each): clear W=0.9658, p=2.17e-09; rain W=0.9823, p=9.23e-06.
- Both normal? False. Test chosen: Mann-Whitney U test (because normality was rejected for at least one group).
- H0: delivery times in clear and rain weather have the same distribution (mean).
- H1: they differ.
- Statistic = 89128.5000, p-value = 4e-15, alpha = 0.05.
- Means: clear 51.50 min, rain 58.28 min.
- Decision: Reject H0: rain changes delivery time, so ETAs must account for weather.

- Type I error: concluding rain changes delivery time when it really does not (we add a pointless weather adjustment). Type II error: missing a real rain delay (customers get ETAs that are too optimistic in rain).

### Test 2: delivery time across the five cities

- Test: Kruskal-Wallis test (chosen from the normality result of test 1).
- H0: mean (distribution of) delivery time is equal in all five cities.
- H1: at least one city differs.
- Statistic = 2.9936, p-value = 0.559, alpha = 0.05.
- City means: {'Bengaluru': 54.11, 'Delhi': 53.73, 'Hyderabad': 53.51, 'Mumbai': 54.0, 'Pune': 54.17}.
- Decision: Do not reject H0: no evidence of city differences, so one ETA model for all cities is reasonable.

### Test 3: payment_mode vs cancelled (chi-square test of independence)

- H0: payment_mode and cancelled are independent.
- H1: they are associated.
- Chi-square = 182.2249, dof = 3, p-value = 2.92e-39, alpha = 0.05.

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

- Decision: Reject H0: cancellation rates differ by payment mode.
- Note: an association does not prove that payment mode causes cancellation, because other factors (such as cash on delivery orders being larger or riskier) can drive both.

### Test 4: 95% confidence interval of mean delivery time

- n = 9568, mean = 53.917, s = 14.557.
- 95% CI = 53.917 +/- 1.96 * 14.557 / sqrt(9568) = [53.625, 54.208] minutes.
- Interpretation: if we repeated the sampling many times, about 95% of such intervals would contain the true mean; it does not mean there is a 95% chance the true mean lies in this one interval.

