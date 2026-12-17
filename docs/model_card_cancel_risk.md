# Model card: cancellation-risk model

## Intended use
Flags orders that are likely to be cancelled at order time, so operations can send a confirmation message or
make a call. It supports staff; it must not be used to refuse service to a customer or to penalise anyone.

## Model
Scikit-learn pipeline saved as `models/cancel_pipeline.joblib` (SHA-256 `ad36cd990062a69f83302d07890620e8f10817508f3186ac00c173b1b5d89cfd`),
first step `build_features`, final model an XGBoost classifier with `scale_pos_weight`. The decision threshold
(0.58) was chosen by business cost on training out-of-fold predictions (missed cancellation INR 120, unnecessary
flag INR 15) and is stored in `models/cancel_threshold.json`.

## Training data
Synthetic orders (seed 2026): 9,568 training orders with 626 cancellations
(6.5%); 2,392 test orders. Leaky columns (`refund_issued`, `delivery_time_min`) are excluded.

## Metrics, overall (test set)
| metric | test set |
|---|---|
| positive rate (test) | 0.0656 |
| PR-AUC | 0.3364 |
| recall at threshold 0.58 | 0.6115 |
| precision at threshold 0.58 | 0.2182 |
| cost, INR per 1,000 orders | 5217.3913 |
| cost at threshold 0.50, INR per 1,000 orders | 5581.1037 |
| cost if nothing is flagged, INR per 1,000 orders | 7876.2542 |

## Metrics by segment (test set)
| city | orders | actual cancellations | selection rate | recall | precision | cost per 1,000 |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1911 | 0.6061 | 0.2020 | 5299.2278 |
| Delhi | 450 | 25 | 0.1622 | 0.6000 | 0.2055 | 4600.0000 |
| Hyderabad | 426 | 29 | 0.1808 | 0.6552 | 0.2468 | 4859.1549 |
| Mumbai | 525 | 29 | 0.1981 | 0.6552 | 0.1827 | 4714.2857 |
| Pune | 473 | 41 | 0.1839 | 0.5610 | 0.2644 | 6596.1945 |

## Limitations
Cancellations are rare and hard to predict, so many flagged orders will not actually cancel. Each city has only 25 to 41 cancellations, so the per-city numbers are noisy. The probabilities are inflated by class weighting and should not be read as real chances.

## Ethical considerations
A flag may only lead to a confirmation message or a support call, never to refusing a customer or giving a worse offer. We watch the selection rate by city, and no personal identifiers are stored in the logs.
