import os
import joblib
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import load_split
from src.utils import md_table

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
TARGET = "cancelled"
REPORT = "reports/partB_neural_challenger.md"
FN_COST, FP_COST = 120, 15
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8

train, test = load_split()
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()

# same fitted preprocessing as Stage 2 (build_features -> imputer/scaler/one-hot), dense arrays
xgb_pipe = joblib.load("models/cancel_pipeline.joblib")
prep = xgb_pipe[:-1]


def dense(X):
    X = X.toarray() if hasattr(X, "toarray") else X
    return np.asarray(X, dtype=np.float32)


X_all, X_te = dense(prep.transform(train)), dense(prep.transform(test))
d_in = X_all.shape[1]

# 20 percent stratified validation hold-out of the training set (seed 42)
fit_idx, val_idx = train_test_split(np.arange(len(y_tr)), test_size=0.2, stratify=y_tr, random_state=SEED)
X_fit, y_fit = X_all[fit_idx], y_tr[fit_idx].astype(np.float32)
X_val, y_val = X_all[val_idx], y_tr[val_idx]
print(f"Input features: {d_in} | fit rows {len(fit_idx)} | validation rows {len(val_idx)}")


# ---------- Task 17: model ----------
class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(d_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)                       # no batch norm, no ReLU on the output
        for layer in (self.fc1, self.fc2, self.out):      # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))             # batch norm BEFORE the activation
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x)


model = MLP(d_in)
by_formula = (d_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_count = sum(p.numel() for p in model.parameters())
assert by_formula == by_count
print(f"Parameters: formula {by_formula} = sum(p.numel()) {by_count}")

# ---------- Task 18: loss and optimiser ----------
pos_weight = torch.tensor((y_fit == 0).sum() / (y_fit == 1).sum(), dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)   # sigmoid + BCE with a weighted positive class
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit)),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))


def logits_of(m, X):
    m.eval()
    with torch.no_grad():                                  # evaluation without gradient tracking
        return m(torch.from_numpy(X)).squeeze(1).numpy()


# ---------- Task 19/20: training loop, scheduler, early stopping ----------
os.makedirs("models", exist_ok=True)
log, best, best_epoch, wait, stopped = [], -1.0, 0, 0, None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                              # 1. zero the gradients
        logits = model(xb).squeeze(1)                      # 2. forward pass
        loss = criterion(logits, yb)                       # 3. loss
        loss.backward()                                    # 4. backward pass
        optimizer.step()                                   # 5. optimiser step
        total += loss.item() * len(xb)
    train_loss = total / len(X_fit)
    val_pr = float(average_precision_score(y_val, logits_of(model, X_val)))
    lr = optimizer.param_groups[0]["lr"]
    log.append([epoch, train_loss, val_pr, f"{lr:.2e}"])
    print(f"epoch {epoch:2d} | loss {train_loss:.4f} | val PR-AUC {val_pr:.4f} | lr {lr:.2e}")
    scheduler.step(val_pr)
    if val_pr > best + 1e-6:
        best, best_epoch, wait = val_pr, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
        if wait >= PATIENCE:
            stopped = epoch
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch} (val PR-AUC {best:.4f})")
            break
if stopped is None:
    print(f"Reached the cap of {MAX_EPOCHS} epochs; best epoch {best_epoch}")

# reload best weights into a freshly built model and compare validation logits
model.load_state_dict(torch.load("models/cancel_mlp.pt"))
fresh = MLP(d_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = float(np.abs(logits_of(model, X_val) - logits_of(fresh, X_val)).max())
assert diff < 1e-6
print(f"Checkpoint reload assertion passed (max abs logit difference {diff:.2e})")


# ---------- Task 21: compare on the test set ----------
def cost_per_1000(y, pred):
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


sig = lambda z: 1 / (1 + np.exp(-z))
p_val = sig(logits_of(model, X_val))
thrs = np.round(np.arange(0.05, 0.9501, 0.01), 2)
mlp_thr = float(thrs[int(np.argmin([cost_per_1000(y_val, (p_val >= t).astype(int)) for t in thrs]))])
print(f"MLP threshold chosen on VALIDATION predictions: {mlp_thr:.2f}")

p_mlp = sig(logits_of(model, X_te))
p_xgb = xgb_pipe.predict_proba(test)[:, 1]
xgb_thr = json.load(open("models/cancel_threshold.json"))["threshold"]


def row(name, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    return [name, thr, float(average_precision_score(y_te, p)), tp / (tp + fn),
            tp / (tp + fp) if tp + fp else 0.0, cost_per_1000(y_te, pred), int(tp), int(fp), int(fn)]


cmp_tab = pd.DataFrame([row("XGBoost (Stage 2)", p_xgb, xgb_thr), row("Neural network (MLP)", p_mlp, mlp_thr)],
                       columns=["model", "threshold", "PR-AUC", "recall", "precision",
                                "cost INR per 1,000 orders", "TP", "FP", "FN"])
print(cmp_tab.to_string(index=False))

# ---------- report ----------
out = ["# Part B, Stage 3: Neural-network challenger", "",
       "## Architecture", "",
       f"Input ({d_in} preprocessed features, the same fitted preprocessing as Stage 2, dense) -> Linear(64) -> "
       "BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). The output layer has neither batch "
       "normalisation nor a ReLU. Linear layers use He (Kaiming) initialisation.", "",
       f"- Parameters by formula: ({d_in}x64+64) + (64x32+32) + (32x1+1) + batch-norm scale and shift (2x64 + 2x32) = **{by_formula}**.",
       f"- Parameters by `sum(p.numel() for p in model.parameters())` = **{by_count}**. They are equal (asserted).", "",
       "## Training set-up", "",
       f"Binary cross-entropy with logits, positive class weighted by {float(pos_weight):.2f} (negatives/positives in "
       "the fitting part); Adam (lr 1e-3); mini-batches of 256 with shuffling; per batch: zero gradients, forward, "
       "loss, backward, optimiser step; evaluation under `torch.no_grad()`. 20 percent of the training set "
       "(stratified, seed 42) is the validation set. ReduceLROnPlateau (factor 0.5, patience 3) on validation "
       "PR-AUC; early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs. Note: the "
       "preprocessing was fitted on the whole training set (as in Stage 2), so scaling statistics were not "
       "refitted on the fitting part only.", "",
       "## Epoch table", "",
       md_table(pd.DataFrame(log, columns=["epoch", "train loss", "val PR-AUC", "learning rate"])), "",
       (f"Early stopping triggered at epoch {stopped}; best epoch {best_epoch} (val PR-AUC {best:.4f})."
        if stopped else f"Training reached the 60-epoch cap; best epoch {best_epoch}."), "",
       f"Best weights saved to `models/cancel_mlp.pt`, reloaded into a freshly constructed model; max absolute "
       f"logit difference on the validation set {diff:.2e} (assertion < 1e-6 passed).", "",
       "## Comparison on the test set", "",
       f"Thresholds follow the Stage 2 rule (lowest cost per 1,000 orders over 0.05 to 0.95, never the test set): "
       f"XGBoost {xgb_thr:.2f} from training out-of-fold predictions; the network {mlp_thr:.2f} from validation predictions.", "",
       md_table(cmp_tab), "",
       "## Recommendation (max 150 words)", "",
       "(Write your own recommendation: which model should be served and why, covering accuracy, "
       "interpretability and operating cost, using the numbers in the table.)", ""]
with open(REPORT, "w") as f:
    f.write("\n".join(out) + "\n")
print("Report written:", REPORT)