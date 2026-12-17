# Model card: delivery-time (ETA) model

## Intended use
Shows a customer an estimated delivery time in minutes when an order is placed. It should be presented as a range,
not as a single promise. It is not meant for rider payments, penalties or any decision about people.

## Model
Scikit-learn pipeline saved as `models/eta_pipeline.joblib` (SHA-256 `2178289070a01fc0301ffbe5e5087e9caf61ef8633c61f0d6beb50c32c44ee85`).
First step `build_features`; then imputation, scaling and one-hot encoding; then the model chosen by lowest
cross-validated RMSE (see `experiments/experiment_log.csv`, FINAL row).

## Training data
Synthetic orders (seed 2026), cleaned and split in Part A: 9,568 training orders; the test set
(2,392 orders) was used once for the final figures. All preprocessing statistics come from the training set.
No real customer data is involved.

## Metrics, overall (test set)
| metric | test set |
|---|---|
| RMSE (min) | 5.5692 |
| MAE (min) | 4.1525 |
| R-squared | 0.8574 |
| baseline RMSE (train mean) | 14.7496 |
| reduction vs baseline (%) | 62.2415 |

## Metrics by segment (test set)
| segment | orders | RMSE (min) |
|---|---|---|
| city: Bengaluru | 518 | 5.3196 |
| city: Delhi | 450 | 5.4157 |
| city: Hyderabad | 426 | 5.4205 |
| city: Mumbai | 525 | 5.4102 |
| city: Pune | 473 | 6.2457 |
| distance < 2 km | 535 | 4.1948 |
| distance 2 to < 5 km | 1076 | 4.7728 |
| distance >= 5 km | 690 | 5.6772 |
| distance missing | 91 | 14.0750 |

## Limitations
-The data is synthetic, so the model would need retraining on real orders. It is least accurate for orders with missing distance, where the typical error is about 14 minutes. Longer trips also have larger errors.

## Ethical considerations
The data is synthetic, so the model would need retraining on real orders. It is least accurate for orders with missing distance, where the typical error is about 14 minutes. Longer trips also have larger errors.
