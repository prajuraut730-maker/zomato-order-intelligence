# Decision records and risk register

## Decision 1: exclude prep_time_min, keep rider_load (ETA and cancellation features)
- **Context:** both columns were in the order data. The actual kitchen time is only known after the kitchen finishes; the rider is assigned when the estimate is shown.
- **Decision:** exclude `prep_time_min` and use the restaurant's `avg_prep_min` instead; keep `rider_load`.
- **Consequence:** no leakage of information from after the order; the API needs only fields available at order time. Some accuracy is lost compared with using the real kitchen time.

## Decision 2: choose the ETA model by cross-validated RMSE, not by the test set
- **Context:** linear models, kNN, forests and XGBoost were tried; the data behave almost linearly.
- **Decision:** Lasso (alpha 0.01) had the lowest mean CV RMSE (5.405 minutes), and was refitted and tested once (test RMSE 5.569, 62.2 percent below the 14.750 baseline).
- **Consequence:** a very small model file and a transparent model; XGBoost was close (5.516) but not better.

## Decision 3: set the cancellation threshold by business cost
- **Context:** a missed cancellation costs INR 120, a needless flag INR 15; only about 6.5 percent of orders cancel.
- **Decision:** threshold 0.58, the lowest out-of-fold cost on the training set; test cost INR 5,217 per 1,000 orders versus 5,581 at 0.50.
- **Consequence:** fewer false alarms at some loss of recall; the threshold must be revisited if the cost figures or the cancellation rate change.

## Decision 4: serve the XGBoost cancellation model, not the neural network
- **Context:** the MLP reached PR-AUC 0.261 and cost 5,562; XGBoost reached 0.336 and 5,217.
- **Decision:** serve XGBoost.
- **Consequence:** better accuracy, SHAP explanations and a small pickle with no PyTorch needed at serving time.

## Decision 5: ground the support assistant with a similarity guard and a numeric check
- **Context:** the 0.5B local model invented a membership price and answered an out-of-scope delivery question.
- **Decision:** refuse when the top similarity is below 0.25, when the model says it does not know, or when a number in the answer is not in the retrieved text.
- **Consequence:** invented numbers are caught; fluent claims without numbers (such as the London answer) can still pass, which is a known gap.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (for example longer distances or more heavy rain) | Medium | ETA and risk quality drop | KS and PSI monitoring; review at PSI 0.1, retrain at PSI above 0.2 |
| Assistant gives an unsupported answer | Medium | Wrong policy information to a customer | Similarity guard, numeric check, human review of poor answers |
| Prompt injection against the assistant | Medium | Rule bypass or data exposure | Two-level input guard; level 2 is weak (recall 0.2), so keep the keyword level |
| Personal data in responses or logs | Low | Privacy breach | Output masking; logs hold no request bodies or identifiers |
| Unequal flagging across cities | Low to medium | Unfair treatment | Monitor selection ratio; evidence is thin (25 to 41 cancellations per city) |
| Loading a malicious model file | Low | Code execution | Load only files built from this repository |