import numpy as np
from src.cleaning import (load_raw, clean_orders, check_cleaned, split_orders,
                          iqr_fences, flag_outliers, impute_train_test,
                          count_missing)

np.random.seed(42)

# ---- cleaning steps 1-4 ----
raw = load_raw()
log = []
clean = clean_orders(raw, log)
check_cleaned(clean)
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# ---- split FIRST, before any statistic ----
train, test = split_orders(clean)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
print("Train rows:", len(train), "| Test rows:", len(test))
print("Cancel rate train/test:", round(train.cancelled.mean(), 4),
      round(test.cancelled.mean(), 4))

# ---- outlier flag (fences from train only) ----
lo, hi = iqr_fences(train)
train, test = flag_outliers(train, test)
n_tr, n_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print(f"IQR fences (train): {lo:.1f} to {hi:.1f}")
print("Outliers flagged: train", n_tr, "| test", n_te)
log.append((f"5. outlier flag (train {n_tr}, test {n_te} flagged; rows kept)",
            len(train) + len(test), count_missing(train) + count_missing(test)))

# train.csv / test.csv keep their missing values
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

# ---- imputation (train statistics only) ----
train_i, test_i, medians, mode = impute_train_test(train, test)
log.append(("6. impute (medians + mode from train)",
            len(train_i) + len(test_i),
            count_missing(train_i) + count_missing(test_i)))
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
print("Train medians:", medians, "| weather mode:", mode)
print("Missing after imputation (train, test):",
      count_missing(train_i), count_missing(test_i))

# ---- report ----
lines = ["# Part A: Data audit", "", "## Cleaning-step log", "",
         "| Step | Rows | Missing cells |", "|---|---|---|"]
for step, rows, miss in log:
    lines.append(f"| {step} | {rows:,} | {miss:,} |")
lines += ["", "## Split and training-only statistics", "",
          f"- Train rows {len(train):,}, test rows {len(test):,} "
          "(80/20, seed 42, stratified on cancelled).",
          f"- IQR fences computed on the training set only: {lo:.1f} to {hi:.1f} INR.",
          f"- Outliers flagged: train {n_tr}, test {n_te} (flagged rows are kept).",
          f"- Imputation medians (train only): {medians}; weather mode (train only): {mode}.",
          "- The test set was never used to compute any median, mode or fence."]
with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(lines) + "\n")