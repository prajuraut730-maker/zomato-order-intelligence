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

(I excluded prep_time_min because it is the real time the kitchen took, which is only known after the food is ready, so it cannot be used when the estimate is shown. The restaurant's average prep time (avg_prep_min) is known in advance and carries much of the same information, so I used that instead. I kept rider_load because the rider is assigned when the order is placed, so the number of orders they already carry is known at that moment.)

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

(Heavy rain is the largest effect: an order in heavy rain takes about 13.9 minutes longer than the same order in clear weather, and ordinary rain adds about 5.8 minutes. Distance adds about 4.1 minutes per extra kilometre (11.2 minutes per standard deviation). These values are close to the pattern built into the data generator (about 14, 6 and 4.2), which suggests the model recovered the real structure. kNN was clearly worse than linear regression (cross-validated RMSE 7.27 at k = 17 against 5.41). The delivery time is almost a linear formula plus noise, so a linear model uses it directly, while kNN has to average neighbours in a space with many features.)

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

**Why Lasso can zero coefficients and Ridge cannot:** (Lasso adds the sum of the absolute coefficients as a penalty. That penalty keeps pulling a weak coefficient with the same force even when it is tiny, so it can end exactly at zero. Ridge adds the sum of squares, whose pull fades as a coefficient gets small, so Ridge makes coefficients small but never exactly zero.

Ridge gives almost the same error as plain linear regression for every alpha up to about 3 (5.4086) and only gets worse at 100 (5.47). With about 9,500 rows and 30 features there is little overfitting for regularisation to fix. Lasso is best at alpha 0.01 (5.405), only marginally better, and then gets worse quickly: at alpha 1 the error is 6.49, and from alpha 31.6 upward every coefficient is zero and the model predicts only the mean (14.56). The 11 zeroed features are ones with no real effect on delivery time in this data: items, cash and wallet payment, three of the four city dummies, hour_sin, rating, restaurant frequency, the pizza cuisine and the medium distance band (distance itself is already in the model))

## 5. Tree ensembles

All fits below use the one ETA validation split (80/20 random split of the training set, seed 42).

### Random forest (200 trees, min_samples_leaf = 10, fitted on the 80 percent part)

| Measure | R-squared |
|---|---|
| Out-of-bag | 0.8363 |
| ETA validation split (20 percent) | 0.8341 |
| Test set (reporting figure only) | 0.8304 |

(The random forest is not overfitting: its out-of-bag R-squared (0.836) and validation R-squared (0.834) are almost identical, because each out-of-bag prediction comes from trees that did not see that row. Even so, the forest's test R-squared (0.830) is below the Lasso model's (0.857), because the data are almost linear and trees approximate straight lines in steps.

Both importance rankings put distance_km first by a wide margin (impurity importance 0.70; shuffling it raises the error by 9.8 minutes), followed by avg_prep_min and the distance-times-rain interaction. They differ only at ranks 4 and 5, where rider_load and peak swap places, and the values are close (0.028 and 0.025; 0.67 and 0.70 minutes), so the disagreement is small. Impurity importance is computed on training data and tends to favour features with many split points, whereas permutation importance measures the loss of accuracy on held-out data.

XGBoost stopped at 168 trees with a validation RMSE of 5.50, close to but not better than the linear models (5.41))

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

The chosen model is run **R04** Lasso (cross-validated RMSE 5.405) was chosen by the stated rule, but it beat the best XGBoost from the random search (run R10, 5.516) by only 0.11 minutes, which is less than the fold standard deviation (about 0.17), so this is a near-tie. The random-search runs range from 5.52 to 5.98, so tuning mattered for XGBoost but did not take it past the linear model. The winner is also the simplest model, which gives a tiny and transparent artefact.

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

(The mean residual is 0.012 minutes, so the model does not systematically over- or under-predict. The mean absolute error is 4.15 minutes, so a typical estimate is off by about 4 minutes, and an RMSE of 5.57 minutes means that, if errors are roughly normal, about 95 percent of estimates fall within roughly 11 minutes of the true time.

Limitations: The model is least reliable for the 91 orders with missing distance (RMSE 14.1 minutes, about 2.5 times the overall error), because the strongest driver was replaced by the training median. Errors also grow with distance, and Pune is somewhat higher (6.2 minutes), which with 473 orders may be chance rather than a real city effect. The data are synthetic and nearly linear, so real traffic and kitchens would be much harder to predict.)

## 8. Saved artefact

- File: `models/eta_pipeline.joblib` (0.00 MB, saved with joblib compress=3).
- SHA-256: `2178289070a01fc0301ffbe5e5087e9caf61ef8633c61f0d6beb50c32c44ee85`
- Reloaded and used to predict five rows of data/test.csv; predictions match the in-memory model.
- Security note: a pickled model file must never be loaded from an untrusted source, because loading it can run arbitrary code.

