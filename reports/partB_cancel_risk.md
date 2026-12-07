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

(Write two sentences in your own words: why accuracy and ROC-AUC are poor headline metrics for a rare event, and why the precision-recall AUC is preferred.)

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

(Write in your own words: the class is just the probability compared with 0.5, so a probability well above the base rate can still give class 0. What does the default model do with the rare class?)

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

(Write in your own words which approach you pick, how the options compare on recall versus precision, and why PR-AUC is the pick criterion.)

