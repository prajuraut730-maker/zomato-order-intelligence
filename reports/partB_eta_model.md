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

