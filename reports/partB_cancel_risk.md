# Part B, Stage 2: Cancellation-risk classifier

## 9. Framing and imbalance diagnostics

- **Positive class:** `cancelled = 1` (the order is cancelled before delivery).
- **Prediction time:** when the order is placed, so only order-time information may be used.

| set | orders | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|---|
| train | 9568 | 8942 | 626 | 0.0654 |
| test | 2392 | 2235 | 157 | 0.0656 |

- Accuracy of a dummy classifier that always predicts 'never cancelled' (test set): **0.9344**.
- Precision-recall AUC of a no-skill classifier equals the positive rate: **0.0656**.



## 10. Leakage audit with evidence

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` as features reaches a test ROC-AUC of **0.9977** (a reporting figure). That is far too good to be true: both columns are recorded after the order outcome, so they are not available at order time. They are removed, and the leak-free feature set is used for everything that follows.

### Leakage register (extended)

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier, no information |
| customer_id | excluded | identifier with 1,800 levels |
| restaurant_id | excluded as raw id | replaced by frequency encoding and restaurant attributes |
| order_ts | decomposed | used only through hour, sine/cosine and the peak flag |
| cancelled | excluded (target) | this is what we predict |
| refund_issued | excluded | recorded after the order outcome; equals 1 for every cancelled order |
| delivery_time_min | excluded | only known after delivery, and cancelled orders may never be delivered |
| is_value_outlier | excluded | derived from order value with training fences, adds nothing at order time |
| prep_time_min | excluded | actual kitchen time is not known when the order is placed (same decision as the ETA model) |
| rider_load | kept | the rider is assigned when the order is placed, so the load is known (same decision as the ETA model) |

## 11. Logistic regression (test set, threshold 0.5, reporting figures)

### Default settings: confusion matrix

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 2228 | 7 |
| actual 1 | 144 | 13 |

### Class-weighted (balanced): confusion matrix

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 1655 | 580 |
| actual 1 | 43 | 114 |

| logistic regression | precision | recall | F1 |
|---|---|---|---|
| default | 0.6500 | 0.0828 | 0.1469 |
| class_weight=balanced | 0.1643 | 0.7261 | 0.2679 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells in code and asserted equal to the library values (tolerance 1e-12).

### Class prediction versus predicted probability (five test orders with the highest default-model probability)

| order_id | predicted_probability | class_at_0.5 | actual |
|---|---|---|---|
| 108498 | 0.8374 | 1 | 1 |
| 108013 | 0.8039 | 1 | 1 |
| 106784 | 0.7613 | 1 | 1 |
| 107570 | 0.7294 | 1 | 1 |
| 101676 | 0.6959 | 1 | 0 |

(Default logistic regression achieved higher precision (0.6500) but very low recall (0.0828), meaning it missed most actual positive cases. After applying class_weight=balanced, recall improved significantly to 0.7261 and F1 increased to 0.2679, showing better detection of positive cases, although precision decreased to 0.1643.)

## 12. Resampling inside the validation loop

Stratified 5-fold cross-validation on the training set (shuffle=True, random_state=42), the same folds for every approach. Approach (c) uses an `imblearn.pipeline.Pipeline` (`build_features` -> preprocessing -> `SMOTE(random_state=42)` -> logistic regression), so the oversampling is applied only to the training part of each fold; validation folds and the test set are never oversampled. XGBoost uses `scale_pos_weight` = 8942 / 626 = 14.28.

| approach | precision | recall | F1 | PR-AUC | ROC-AUC | PR-AUC fold SD |
|---|---|---|---|---|---|---|
| (a) LogReg default | 0.5108 | 0.0559 | 0.1003 | 0.2606 | 0.7787 | 0.0336 |
| (b) LogReg class weights | 0.1528 | 0.6854 | 0.2498 | 0.2521 | 0.7766 | 0.0326 |
| (c) LogReg + SMOTE (in fold) | 0.1531 | 0.6838 | 0.2500 | 0.2512 | 0.7739 | 0.0320 |
| (d) RandomForest class weights | 0.2488 | 0.4218 | 0.3124 | 0.2490 | 0.7686 | 0.0349 |
| (e) XGBoost scale_pos_weight | 0.1703 | 0.6549 | 0.2701 | 0.2656 | 0.7797 | 0.0314 |

**Best approach by mean cross-validated PR-AUC: (e) XGBoost scale_pos_weight** (gap to the runner-up 0.0051, fold standard deviation of the best 0.0314).
The gap is **smaller than one fold standard deviation, so this is a near-tie**; the stated criterion still decides.

(Stratified 5-fold cross-validation was used to compare different techniques for handling imbalanced data, ensuring SMOTE was applied only to training folds to avoid data leakage. XGBoost with scale_pos_weight achieved the highest mean PR-AUC (0.2656), making it the best approach by the selected criterion, although the small difference from the runner-up indicates a near-tie.)

## 13. Interpretable tree and pruning

| tree | depth | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|---|
| unpruned (no depth limit) | 21 | 1.0000 | 0.0784 | 0.9216 |
| pruned (max_depth=4, min_samples_leaf=40) | 4 | 0.2145 | 0.2150 | -0.0005 |

Root Gini impurity by hand: 1 - (0.934574^2 + 0.065426^2) = 0.1222916096; library root impurity = 0.1222916096; assertion within 1e-9 passed.

(The unpruned decision tree had a depth of 21 and achieved a perfect training PR-AUC score of 1.0000, but its test PR-AUC was only 0.0784. This shows that the tree was overfitting the training data instead of learning patterns that could work well on new data.

After applying pruning (max_depth=4 and min_samples_leaf=40), the tree became much simpler. Its training PR-AUC decreased to 0.2145, while the test PR-AUC improved significantly to 0.2150.

The train-test gap reduced from 0.9216 to almost zero (-0.0005). This happened because pruning limited the tree's complexity and prevented it from memorizing the training data. As a result, the model became more balanced and generalized better to unseen data.)

### Pruned tree rules (depth at most 4)

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.10
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.22
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.22
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- class: 0

```

## 14. Threshold tuning by business cost

Costs: a missed cancellation (false negative) costs INR 120; a flag on an order that would have been completed (false positive) costs INR 15. Cost per 1,000 orders = (120 x FN + 15 x FP) / orders x 1,000. Out-of-fold probabilities of the chosen approach ((e) XGBoost scale_pos_weight) on the **training set** were swept from 0.05 to 0.95 in steps of 0.01.

**Chosen threshold: 0.58** (saved in `models/cancel_threshold.json`). It was chosen on training out-of-fold predictions only.

Test-set results at the fixed threshold and at 0.5:

| threshold | cost INR per 1,000 orders | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| chosen threshold 0.58 | 5217.3913 | 0.6115 | 0.2182 | 1891 | 344 | 61 | 96 |
| default 0.50 | 5581.1037 | 0.6815 | 0.1792 | 1745 | 490 | 50 | 107 |

Every 5th threshold of the sweep (the full sweep is computed by the script):

| threshold | cost per 1,000 orders |
|---|---|
| 0.0500 | 13670.5686 |
| 0.1000 | 12660.9532 |
| 0.1500 | 11318.9799 |
| 0.2000 | 9936.2458 |
| 0.2500 | 8857.6505 |
| 0.3000 | 7780.6229 |
| 0.3500 | 7208.4030 |
| 0.4000 | 6615.8027 |
| 0.4500 | 6148.6204 |
| 0.5000 | 5846.0493 |
| 0.5500 | 5651.6513 |
| 0.6000 | 5730.0376 |
| 0.6500 | 5784.9080 |
| 0.7000 | 5947.9515 |
| 0.7500 | 6117.2659 |
| 0.8000 | 6611.0995 |
| 0.8500 | 7106.5008 |
| 0.9000 | 7492.1614 |
| 0.9500 | 7816.6806 |

(The chosen threshold of 0.58 reduces the estimated business cost to INR 5,217 per 1,000 orders, compared with INR 5,581 at the default threshold of 0.50. This saves approximately INR 364 (6.5%) per 1,000 orders, although recall decreases slightly because the model flags fewer cancellations)

## 15. Explanation with SHAP

SHAP values from `shap.TreeExplainer` on the XGBoost model, computed on the test orders. For XGBoost the raw output is the log-odds margin (`predict(X, output_margin=True)`), so the check is: base value + sum of SHAP values = margin, within 1e-4. It passed for all three orders.

### Global importance: five features with the highest mean absolute SHAP value

| rank | feature | mean |SHAP| (log-odds) |
|---|---|---|
| 1 | rider_load | 0.4587 |
| 2 | distance_km | 0.4367 |
| 3 | order_value_inr | 0.4095 |
| 4 | payment_mode_cod | 0.4094 |
| 5 | promo_used | 0.2365 |

### Three test orders

| order | order_id | predicted probability | base value | top 3 contributions (log-odds) | raw margin |
|---|---|---|---|---|---|
| highest predicted risk | 107570 | 0.9476 | 0.0001 | distance_km +0.863; weather_heavy_rain +0.775; payment_mode_cod +0.531 | 2.8948 |
| near the median | 110674 | 0.2981 | 0.0001 | rider_load +0.791; order_value_inr -0.479; distance_km -0.468 | -0.8564 |
| lowest predicted risk | 104266 | 0.0078 | 0.0001 | rider_load -1.150; avg_prep_min -0.975; promo_used -0.912 | -4.8406 |

- **highest predicted risk** (order 107570, probability 0.948): main drivers are distance_km +0.863; weather_heavy_rain +0.775; payment_mode_cod +0.531. (This order has a high cancellation risk mainly due to long delivery distance, heavy rain and cash-on-delivery payment)
- **near the median** (order 110674, probability 0.298): main drivers are rider_load +0.791; order_value_inr -0.479; distance_km -0.468. (High rider workload increases the cancellation risk, while higher order value and shorter delivery distance help reduce it.)
- **lowest predicted risk** (order 104266, probability 0.008): main drivers are rider_load -1.150; avg_prep_min -0.975; promo_used -0.912. (This order has a very low cancellation risk because rider workload, average preparation time and promotional offers contribute towards reducing the risk.)

## 16. Saved artefacts

- `models/cancel_pipeline.joblib` (0.05 MB; first step `build_features`); SHA-256 `ad36cd990062a69f83302d07890620e8f10817508f3186ac00c173b1b5d89cfd`.
- `models/cancel_threshold.json` holds the cost-chosen threshold.
- Security note: never load a pickled model from an untrusted source.

