# Part C: Customer segmentation, anomaly detection and recommendation

## 1. K-Means: choosing K

Four behavioural columns standardised; K-Means with 10 initialisations, seed 42. The Dunn index is computed from its definition (minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster).

| K | WCSS | Dunn index |
|---|---|---|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Chosen K = 3. (Write your own justification using BOTH columns: where does the WCSS curve bend, and what does the Dunn index say at that K?)

## 2. Segment profiles and PCA

Size and mean of every original (unscaled) feature per segment:

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|
| Late-night big spenders | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Add late-night rider capacity and premium restaurant listings |
| Occasional budget users | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Run reactivation nudges to raise order frequency |
| Promo-driven frequent orderers | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Send targeted coupon bundles and loyalty offers |

(Check the names and actions against the means in the table and rewrite them in your own words.)

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed for 95 percent of the variance: **3**. Sum of explained-variance ratios = 1.000000.

Two-dimensional PCA coordinates of each cluster centroid:

| segment | PC1 | PC2 |
|---|---|---|
| Late-night big spenders | 1.4340 | 2.2305 |
| Occasional budget users | -1.5106 | 0.0398 |
| Promo-driven frequent orderers | 1.2697 | -1.2700 |

(Write two sentences on a limitation of PCA for these data, for example that it is linear and that each component mixes the original features, which makes it harder to explain to the business.)

## 3. Anomaly detection

Cleaned orders, training and test together (11,960 rows; missing numeric values filled with the median). Scored against `anomaly_truth.csv`: all 120 of the 120 injected anomalies are present in the cleaned orders (none was removed by the cleaning rules), so recall is computed against all of them.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score |z| > 3 on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity of the isolation forest

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| Isolation forest (contamination 0.005) | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation forest (contamination 0.02) | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Skewness of order_value_inr (all cleaned orders) = 10.455.

(In at most 120 words: which method you would deploy, judging from your own table, and when a z-score rule fails (strong skew, masking of the mean and standard deviation by many extreme values) and whether those conditions are present here.)

## 5. Item-based collaborative filtering

- Rating matrix: 3000 users x 80 restaurants, 19,694 ratings, **sparsity 0.9179**.
- 20 percent of ratings held out at random (seed 42): 15,755 training, 3,939 test.
- Similarities and user means are fitted on the 80 percent training ratings only; each user's ratings are mean-centred with that user's training mean; item-item cosine similarity uses 0 for unrated entries.
- **Neighbour rule:** for user u and restaurant i, take the restaurants u rated in training that have positive similarity to i, keep the (at most) 10 most similar (ties: smaller restaurant_id), and predict u's mean + sum(sim x u's centred rating) / sum(|sim|). With no positive neighbour, predict u's mean; with no training rating at all, the global training mean.

| predictor | test RMSE |
|---|---|
| global-mean predictor | 1.1751 |
| item-based collaborative filtering | 1.0055 |

(Say which is lower and give one reason grounded in the sparsity figure.)

### Top-5 recommendations (refit on all ratings; restaurants the user already rated are excluded)

| user_id | rank | restaurant_id | predicted rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.4691 |
| 1 | 2 | 58 | 2.3439 |
| 1 | 3 | 56 | 2.2886 |
| 1 | 4 | 46 | 2.2824 |
| 1 | 5 | 6 | 2.2787 |
| 2 | 1 | 42 | 4.7815 |
| 2 | 2 | 68 | 4.7236 |
| 2 | 3 | 10 | 4.6988 |
| 2 | 4 | 8 | 4.6801 |
| 2 | 5 | 59 | 4.6446 |
| 3 | 1 | 1 | 4.0000 |
| 3 | 2 | 11 | 4.0000 |
| 3 | 3 | 12 | 4.0000 |
| 3 | 4 | 13 | 4.0000 |
| 3 | 5 | 14 | 4.0000 |

