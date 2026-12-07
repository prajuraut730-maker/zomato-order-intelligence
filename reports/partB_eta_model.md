# Part B, Stage 1: Delivery-time (ETA) regression

## 1. Problem framing

- **Business goal:** show customers a delivery time they can trust.
- **ML problem:** supervised regression; target `delivery_time_min` (minutes).
- **Success metric:** RMSE in minutes (MAE and R-squared are also reported).
- **Baseline:** predict the training-set mean (53.92 min) for every order; test RMSE = 14.750 min (a reporting figure, not used for any choice).
- **Success criterion:** final test RMSE <= 10.325 min, i.e. at least 30 percent below the baseline.

## 2. Features and leakage register

`build_features(df, freq_counts)` (in `src/features.py`) joins restaurants.csv, extracts hour and a peak flag (19 to 21), encodes the hour with sine and cosine, frequency-encodes restaurant_id from training-set counts, and adds an interaction (distance_km x rain indicator) and a binned feature (distance band with cuts at 2.0 and 5.0 km, plus an 'unknown' band for missing distance). It is the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, so the counts travel inside the pickled pipeline. The counts use no target, so computing them once on the whole training set is acceptable. Imputation, scaling and one-hot encoding (unknown categories ignored) are fitted on training data only.

Linear-family models use `OneHotEncoder(drop='first')`. Design matrix (with intercept) rank = 31; columns + intercept = 31; they are equal, so it has full column rank.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier, carries no information about delivery time |
| customer_id | excluded | identifier with 1,800 levels; not a causal driver |
| restaurant_id | excluded as raw id | replaced by training-count frequency encoding and restaurant attributes |
| order_ts | decomposed | used only through hour, sine/cosine of hour and the peak flag |
| delivery_time_min | excluded (target) | this is what we predict |
| cancelled | excluded | order outcome, not known when the estimate is shown |
| refund_issued | excluded | recorded after the order outcome (leaky on purpose) |
| is_value_outlier | excluded | added in Part A; derived from order value with training fences, no extra information |
| prep_time_min | excluded | actual kitchen time is only known after the kitchen finishes; restaurant avg_prep_min is used instead |
| rider_load | kept | the rider is assigned when the estimate is shown, so the load is known |

## 3. Linear regression and kNN

### kNN: mean 5-fold CV RMSE for each k (shuffle, seed 42)

| k | mean_cv_rmse |
|---|---|
| 3 | 7.9503 |
| 5 | 7.5636 |
| 7 | 7.3823 |
| 9 | 7.3026 |
| 11 | 7.2902 |
| 13 | 7.2733 |
| 15 | 7.2725 |
| 17 | 7.2709 |
| 19 | 7.2850 |
| 21 | 7.3041 |
| 23 | 7.3225 |
| 25 | 7.3496 |
| 27 | 7.3632 |
| 29 | 7.3747 |
| 31 | 7.3888 |

Chosen k = 17.

### Linear regression: three largest coefficients (by absolute value)

Numeric features are standardised; baseline categories (dropped by `drop='first'`): city = Bengaluru, weather = clear, payment_mode = card, cuisine = Biryani, distance_band = long.

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.8920 | orders with weather = heavy_rain take +13.89 min versus the baseline category weather = clear, other features equal |
| num__distance_km | 11.2400 | +11.24 min per 1 standard deviation of distance_km (+4.146 min per original unit) |
| cat__weather_rain | 5.8230 | orders with weather = rain take +5.82 min versus the baseline category weather = clear, other features equal |

## 4. Regularisation

Penalty strength chosen by exhaustive grid search with 5-fold CV (shuffle, seed 42) over 13 log-spaced values from 1e-4 to 100 (ElasticNet uses l1_ratio = 0.5). Mean CV RMSE per alpha:

| alpha | Ridge_cv_rmse | Lasso_cv_rmse | ElasticNet_cv_rmse |
|---|---|---|---|
| 0.0001 | 5.4086 | 5.4085 | 5.4085 |
| 0.0003162 | 5.4086 | 5.4084 | 5.4085 |
| 0.001 | 5.4086 | 5.4080 | 5.4084 |
| 0.003162 | 5.4086 | 5.4069 | 5.4095 |
| 0.01 | 5.4086 | 5.4051 | 5.4224 |
| 0.03162 | 5.4086 | 5.4099 | 5.4992 |
| 0.1 | 5.4086 | 5.4606 | 5.7338 |
| 0.3162 | 5.4086 | 5.7786 | 6.2092 |
| 1 | 5.4086 | 6.4877 | 7.6168 |
| 3.162 | 5.4086 | 8.6740 | 10.6956 |
| 10 | 5.4096 | 13.5031 | 13.6479 |
| 31.62 | 5.4183 | 14.5551 | 14.5551 |
| 100 | 5.4715 | 14.5551 | 14.5551 |

Chosen alphas: Ridge = 1, Lasso = 0.01, ElasticNet = 0.001.

With the chosen Lasso alpha, **11 of 30** coefficients are exactly zero: num__items, num__hour_sin, num__rating, num__rest_freq, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza, cat__distance_band_medium. A zeroed dummy means that level is no different from its baseline category.

**Why Lasso can zero coefficients and Ridge cannot:** (write this in your own words: the L1 penalty has a sharp corner at zero, so the optimum can land exactly on zero, while the L2 penalty only shrinks coefficients smoothly towards zero without reaching it.)

## 5. Tree ensembles

All fits below use the one ETA validation split (80/20 random split of the training set, seed 42).

### Random forest (200 trees, min_samples_leaf = 10, fitted on the 80 percent part)

| Measure | R-squared |
|---|---|
| Out-of-bag | 0.8363 |
| ETA validation split (20 percent) | 0.8341 |
| Test set (reporting figure only) | 0.8304 |

(Write your comparison of the OOB and validation figures in your own words.)

### Random forest: five most important features by two methods

| rank | impurity_feature | impurity_importance | permutation_feature | permutation_rmse_increase_min |
|---|---|---|---|---|
| 1 | distance_km | 0.6956 | distance_km | 9.8484 |
| 2 | avg_prep_min | 0.1294 | avg_prep_min | 2.8517 |
| 3 | dist_x_rain | 0.0579 | dist_x_rain | 1.3881 |
| 4 | rider_load | 0.0276 | peak | 0.6989 |
| 5 | peak | 0.0245 | rider_load | 0.6722 |

(Permutation importance was measured on the ETA validation split, 5 repeats. Write one sentence on why the two rankings may disagree, for example impurity importance is computed from training splits and can favour features with many split points or correlated features, while permutation importance measures the actual loss in accuracy on held-out data.)

### XGBoost with early stopping

Early stopping (patience 50) was evaluated on the same ETA validation split: **best iteration = 168**, validation RMSE = 5.501 min. Early stopping is used only in this fit; the cross-validated run uses a fixed tree count.

