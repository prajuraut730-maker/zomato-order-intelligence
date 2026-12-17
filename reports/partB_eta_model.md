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

**Why Lasso can zero coefficients and Ridge cannot:** (The L1 penalty has a sharp corner at zero, so the optimum can land exactly on zero, while the L2 penalty only shrinks coefficients smoothly towards zero without reaching it.)

## 5. Tree ensembles

All fits below use the one ETA validation split (80/20 random split of the training set, seed 42).

### Random forest (200 trees, min_samples_leaf = 10, fitted on the 80 percent part)

| Measure | R-squared |
|---|---|
| Out-of-bag | 0.8363 |
| ETA validation split (20 percent) | 0.8341 |
| Test set (reporting figure only) | 0.8304 |

(The Random Forest achieved very similar R-squared scores for Out-of-Bag (0.8363) and validation (0.8341), showing that the model performs consistently on unseen data. The small difference between the two scores suggests that the model generalizes well without significant overfitting.)

### Random forest: five most important features by two methods

| rank | impurity_feature | impurity_importance | permutation_feature | permutation_rmse_increase_min |
|---|---|---|---|---|
| 1 | distance_km | 0.6956 | distance_km | 9.8484 |
| 2 | avg_prep_min | 0.1294 | avg_prep_min | 2.8517 |
| 3 | dist_x_rain | 0.0579 | dist_x_rain | 1.3881 |
| 4 | rider_load | 0.0276 | peak | 0.6989 |
| 5 | peak | 0.0245 | rider_load | 0.6722 |

(Permutation importance was measured on the ETA validation split, 5 repeats. The two rankings may differ because impurity importance is calculated from training splits and can favour features with many possible split points or correlated features, whereas permutation importance measures how much prediction accuracy drops when a feature is shuffled on unseen validation data.)

### XGBoost with early stopping

Early stopping (patience 50) was evaluated on the same ETA validation split: **best iteration = 168**, validation RMSE = 5.501 min. Early stopping is used only in this fit; the cross-validated run uses a fixed tree count.

## 6. Validation protocol, tuning and experiment log

No selection used the test set. Models were compared by mean 5-fold CV RMSE on the training set (shuffle, seed 42) and by RMSE on the ETA validation split. Tuning: an **exhaustive grid search** (13 alphas) for Ridge, Lasso and ElasticNet in section 4, and a **randomised search** (20 sampled configurations) for XGBoost below. Every run is in `experiments/experiment_log.csv` (28 rows including the FINAL row; `data_version` = SHA-256 of data/train.csv = `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`).

### Randomised search results (XGBoost, 20 configurations)

| run_id | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|
| R08 | 5.8410 | 0.2103 | 5.7929 |
| R09 | 5.5679 | 0.1995 | 5.5552 |
| R10 | 5.5156 | 0.1781 | 5.4968 |
| R11 | 5.6634 | 0.1827 | 5.6705 |
| R12 | 5.6865 | 0.2006 | 5.6642 |
| R13 | 5.8935 | 0.2003 | 5.8400 |
| R14 | 5.7737 | 0.1989 | 5.7250 |
| R15 | 5.6303 | 0.1837 | 5.5875 |
| R16 | 5.5748 | 0.1913 | 5.5760 |
| R17 | 5.6612 | 0.2015 | 5.6771 |
| R18 | 5.9829 | 0.1739 | 6.0097 |
| R19 | 5.7406 | 0.1629 | 5.7276 |
| R20 | 5.7150 | 0.1687 | 5.7112 |
| R21 | 5.5501 | 0.1785 | 5.5394 |
| R22 | 5.5718 | 0.1841 | 5.5369 |
| R23 | 5.5274 | 0.1848 | 5.4770 |
| R24 | 5.7669 | 0.1663 | 5.8077 |
| R25 | 5.6918 | 0.1935 | 5.7023 |
| R26 | 5.5507 | 0.1977 | 5.5552 |
| R27 | 5.8293 | 0.1842 | 5.8223 |

The chosen model is run **R04** (Lasso), selected by the lowest mean CV RMSE (5.405 min). It was refitted on the whole training set and evaluated once on the test set.

### Final result

| Item | Value |
|---|---|
| Baseline test RMSE (train mean) | 14.750 min |
| Target (30 percent lower) | 10.325 min |
| FINAL test RMSE | 5.569 min |
| FINAL test MAE | 4.152 min |
| FINAL test R-squared | 0.8574 |
| Reduction vs baseline | 62.2 percent |
| Success criterion met? | Yes |

## 7. Residual and segment analysis (test set)

Residual = actual minus predicted: mean = 0.012 min, standard deviation = 5.570 min.

Distance bands: short < 2 km, medium 2 to < 5 km, long >= 5 km. Orders with missing distance_km fall in no band and are reported separately.

| segment | orders | rmse_min | residual_sd_min |
|---|---|---|---|
| city: Bengaluru | 518 | 5.3196 | 5.3247 |
| city: Delhi | 450 | 5.4157 | 5.4183 |
| city: Hyderabad | 426 | 5.4205 | 5.4266 |
| city: Mumbai | 525 | 5.4102 | 5.4114 |
| city: Pune | 473 | 6.2457 | 6.2447 |
| distance: short (< 2 km) | 535 | 4.1948 | 4.1968 |
| distance: medium (2 to < 5 km) | 1076 | 4.7728 | 4.7749 |
| distance: long (>= 5 km) | 690 | 5.6772 | 5.6803 |
| distance missing | 91 | 14.0750 | 14.1517 |

(The prediction error generally increases with delivery distance: short-distance orders have an RMSE of 4.19 minutes, medium-distance orders 4.77 minutes, and long-distance orders 5.68 minutes. This means longer deliveries are less predictable, so the estimated delivery time should ideally be displayed as a time range rather than an exact time, especially for long-distance orders.)

## 8. Saved artefact

- File: `models/eta_pipeline.joblib` (0.00 MB, saved with joblib compress=3).
- SHA-256: `2178289070a01fc0301ffbe5e5087e9caf61ef8633c61f0d6beb50c32c44ee85`
- Reloaded and used to predict five rows of data/test.csv; predictions match the in-memory model.
- Security note: a pickled model file must never be loaded from an untrusted source, because loading it can run arbitrary code.

