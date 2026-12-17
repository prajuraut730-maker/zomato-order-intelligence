# Part B, Stage 3: Neural-network challenger

## Architecture

Input (35 preprocessed features, the same fitted preprocessing as Stage 2, dense) -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). The output layer has neither batch normalisation nor a ReLU. Linear layers use He (Kaiming) initialisation.

- Parameters by formula: (35x64+64) + (64x32+32) + (32x1+1) + batch-norm scale and shift (2x64 + 2x32) = **4609**.
- Parameters by `sum(p.numel() for p in model.parameters())` = **4609**. They are equal (asserted).

## Training set-up

Binary cross-entropy with logits, positive class weighted by 14.28 (negatives/positives in the fitting part); Adam (lr 1e-3); mini-batches of 256 with shuffling; per batch: zero gradients, forward, loss, backward, optimiser step; evaluation under `torch.no_grad()`. 20 percent of the training set (stratified, seed 42) is the validation set. ReduceLROnPlateau (factor 0.5, patience 3) on validation PR-AUC; early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs. Note: the preprocessing was fitted on the whole training set (as in Stage 2), so scaling statistics were not refitted on the fitting part only.

## Epoch table

| epoch | train loss | val PR-AUC | learning rate |
|---|---|---|---|
| 1 | 1.2614 | 0.2028 | 1.00e-03 |
| 2 | 1.1328 | 0.2292 | 1.00e-03 |
| 3 | 1.0742 | 0.2412 | 1.00e-03 |
| 4 | 1.0442 | 0.2539 | 1.00e-03 |
| 5 | 1.0156 | 0.2562 | 1.00e-03 |
| 6 | 0.9887 | 0.2628 | 1.00e-03 |
| 7 | 0.9647 | 0.2607 | 1.00e-03 |
| 8 | 0.9445 | 0.2561 | 1.00e-03 |
| 9 | 0.9277 | 0.2552 | 1.00e-03 |
| 10 | 0.9136 | 0.2503 | 1.00e-03 |
| 11 | 0.9013 | 0.2523 | 5.00e-04 |
| 12 | 0.8892 | 0.2501 | 5.00e-04 |
| 13 | 0.8794 | 0.2501 | 5.00e-04 |
| 14 | 0.8734 | 0.2471 | 5.00e-04 |

Early stopping triggered at epoch 14; best epoch 6 (val PR-AUC 0.2628).

Best weights saved to `models/cancel_mlp.pt`, reloaded into a freshly constructed model; max absolute logit difference on the validation set 0.00e+00 (assertion < 1e-6 passed).

## Comparison on the test set

Thresholds follow the Stage 2 rule (lowest cost per 1,000 orders over 0.05 to 0.95, never the test set): XGBoost 0.58 from training out-of-fold predictions; the network 0.69 from validation predictions.

| model | threshold | PR-AUC | recall | precision | cost INR per 1,000 orders | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| XGBoost (Stage 2) | 0.5800 | 0.3364 | 0.6115 | 0.2182 | 5217.3913 | 96 | 344 | 61 |
| Neural network (MLP) | 0.6900 | 0.2606 | 0.4395 | 0.2738 | 5562.2910 | 69 | 183 | 88 |

## Recommendation (max 150 words)

(XGBoost should be selected for deployment because it delivers better cancellation prediction performance, with a higher PR-AUC of 0.3364 compared with 0.2606 for the neural network. It also identifies more actual cancellations (recall 0.6115 vs. 0.4395) and has a lower operating cost of INR 5,217 per 1,000 orders compared with INR 5,562 for the MLP. Although the neural network offers slightly higher precision (0.2738 vs. 0.2182), XGBoost provides better overall performance and reduces missed cancellations. Additionally, XGBoost supports SHAP explanations, making it easier for the operations team to understand the factors influencing predictions. Its lower operating cost and interpretability make it the more practical choice for production deployment.)

