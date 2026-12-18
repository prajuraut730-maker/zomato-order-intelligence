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

Chosen K = 3. (K = 3 is selected because the WCSS drops sharply from 3587.04 (K=2) to 900.64 (K=3), after which the reduction becomes much smaller, indicating an elbow at K=3. Additionally, K=3 has the highest Dunn index (0.3342), suggesting better-separated and more compact clusters compared with the other values of K.

From K = 4 upward the Dunn index collapses to between 0.01 and 0.03, which means that at least two clusters touch, and the further drop in WCSS (901 to 812) is small compared with the drop to K = 3. This matches the data, which were built from three behavioural groups.)

## 2. Segment profiles and PCA

Size and mean of every original (unscaled) feature per segment:

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|
| Late-night big spenders | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Add late-night rider capacity and premium restaurant listings |
| Occasional budget users | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Run reactivation nudges to raise order frequency |
| Promo-driven frequent orderers | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Send targeted coupon bundles and loyalty offers |

(1. Late-night high-value customers (338 users): These customers place around 5 orders per month, spend the most per order (₹647), and have a high late-night ordering share (40%). Action: Ensure sufficient late-night rider availability and promote premium restaurant options.

2. Occasional low-spending customers (842 users): These customers place around 3 orders per month, have the lowest average order value (₹281), and rarely order late at night. Action: Use reactivation campaigns and personalised offers to encourage more frequent orders.

3. Frequent promotion-driven customers (620 users): These customers place around 9 orders per month, have an average order value of ₹421, and use promotions frequently (45%). Action: Offer targeted coupons, promotional bundles and loyalty rewards to retain them and encourage repeat purchases.)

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

(The first two components keep 93.9 percent of the variance, but 95 percent needs three, so a two-dimensional picture hides about 6 percent of the structure. Each component is also a mix of all four features, so a business team cannot read "PC1" directly as a customer behaviour.)

## 3. Anomaly detection

Cleaned orders, training and test together (11,960 rows; missing numeric values filled with the median). Scored against `anomaly_truth.csv`: all 120 of the 120 injected anomalies are present in the cleaned orders (none was removed by the cleaning rules), so recall is computed against all of them.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score |z| > 3 on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

(All three methods find most of the injected anomalies because they are extreme: 14,000 to 40,000 INR against a normal basket under about 2,000 (the training IQR fence is 2,059). The IQR rule is the least precise because its fence is tight and it also flags 36 genuinely large but normal orders.)

## 4. Sensitivity of the isolation forest

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| Isolation forest (contamination 0.005) | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation forest (contamination 0.02) | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Skewness of order_value_inr (all cleaned orders) = 10.455.

(I would deploy the z-score rule on order_value_inr: it flagged exactly 120 orders, all true anomalies (precision, recall and F1 of 1.0). The IQR rule also found all 120 but flagged 36 normal orders too (precision 0.77). The isolation forest missed 3 at contamination 0.01 and depends on guessing that rate: at 0.005 recall fell to 0.50, at 0.02 precision fell to 0.50. A z-score rule fails when strong skew or many extreme values inflate the mean and standard deviation (masking). Skew is present here (10.455), but masking is not: only 1% of orders are extreme and far above the rest, so the rule may not hold if anomalies were more common.)

## 5. Item-based collaborative filtering

- Rating matrix: 3000 users x 80 restaurants, 19,694 ratings, **sparsity 0.9179**.
- 20 percent of ratings held out at random (seed 42): 15,755 training, 3,939 test.
- Similarities and user means are fitted on the 80 percent training ratings only; each user's ratings are mean-centred with that user's training mean; item-item cosine similarity uses 0 for unrated entries.
- **Neighbour rule:** for user u and restaurant i, take the restaurants u rated in training that have positive similarity to i, keep the (at most) 10 most similar (ties: smaller restaurant_id), and predict u's mean + sum(sim x u's centred rating) / sum(|sim|). With no positive neighbour, predict u's mean; with no training rating at all, the global training mean.

| predictor | test RMSE |
|---|---|
| global-mean predictor | 1.1751 |
| item-based collaborative filtering | 1.0055 |

(Item-based collaborative filtering achieved a lower test RMSE of 1.0055 compared with 1.1751 for the global-mean predictor, indicating better rating predictions. Despite the high data sparsity of 91.79%, it performs better by using similarities between restaurants and users' past ratings to make personalised recommendations.

 Users have only about 6.6 ratings each on average (5.3 in the training part), so each prediction rests on few neighbours; even so, the item-based RMSE is about 14 percent lower than the global mean. User 3 has only three ratings, so every prediction equals the user's mean of 4.0 and the list (1, 11, 12, 13, 14) is decided only by the tie-break on restaurant_id; this is the cold-start problem and the list carries no real information. User 1's best predicted ratings are only about 2.3 to 2.5, so the model expects this user to be lukewarm about any unseen restaurant, while user 2's are above 4.6.)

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

