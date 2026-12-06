import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from src.features import (load_split, get_freq_counts, make_pipeline,
                          eta_validation_split, NUM_COLS, CAT_COLS)
from src.utils import rmse, sha256_file, md_table

np.random.seed(42)
TARGET = "delivery_time_min"
REPORT = "reports/partB_eta_model.md"
LOG = "experiments/experiment_log.csv"
KFOLD = KFold(n_splits=5, shuffle=True, random_state=42)

train, test = load_split()
freq = get_freq_counts(train)
tr_fit, val = eta_validation_split(train)        # the single ETA validation split
DATA_VERSION = sha256_file("data/train.csv")
print("train.csv SHA-256:", DATA_VERSION)

runs = []


def record(name, pipe, params, notes=""):
    """CV on the full training set + validation-split fit. NEVER touches the test set."""
    cv = cross_validate(pipe, train, train[TARGET], cv=KFOLD,
                        scoring="neg_root_mean_squared_error")
    r = -cv["test_score"]
    fitted = clone(pipe).fit(tr_fit, tr_fit[TARGET])
    v = rmse(val[TARGET], fitted.predict(val))
    runs.append(dict(run_id=f"R{len(runs) + 1:02d}", model=name, data_version=DATA_VERSION,
                     params_json=json.dumps(params, default=str, sort_keys=True),
                     cv_rmse_mean=r.mean(), cv_rmse_std=r.std(), val_rmse=v,
                     test_rmse="", test_mae="", test_r2="", notes=notes))
    print(f"{name}: cv_rmse={r.mean():.3f} (+/-{r.std():.3f}) val_rmse={v:.3f}")


# ============ Task 1: framing and baseline ============
base_mean = train[TARGET].mean()
base_rmse = rmse(test[TARGET], np.full(len(test), base_mean))
target_rmse = 0.70 * base_rmse
print(f"Baseline (train mean {base_mean:.2f}) test RMSE = {base_rmse:.3f}; target <= {target_rmse:.3f}")

out = ["# Part B, Stage 1: Delivery-time (ETA) regression", "",
       "## 1. Problem framing", "",
       "- **Business goal:** show customers a delivery time they can trust.",
       f"- **ML problem:** supervised regression; target `{TARGET}` (minutes).",
       "- **Success metric:** RMSE in minutes (MAE and R-squared are also reported).",
       f"- **Baseline:** predict the training-set mean ({base_mean:.2f} min) for every order; "
       f"test RMSE = {base_rmse:.3f} min (a reporting figure, not used for any choice).",
       f"- **Success criterion:** final test RMSE <= {target_rmse:.3f} min, "
       "i.e. at least 30 percent below the baseline.", ""]

# ============ Task 2: features, rank check, leakage register ============
lin = make_pipeline(LinearRegression(), freq, linear=True).fit(train, train[TARGET])
Xd = lin[:-1].transform(train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd])))
print(f"Linear-family design matrix: rank {rank} vs columns+intercept {Xd.shape[1] + 1}")
assert rank == Xd.shape[1] + 1, "design matrix is rank deficient"

leak = pd.DataFrame([
    ["order_id", "excluded", "identifier, carries no information about delivery time"],
    ["customer_id", "excluded", "identifier with 1,800 levels; not a causal driver"],
    ["restaurant_id", "excluded as raw id", "replaced by training-count frequency encoding and restaurant attributes"],
    ["order_ts", "decomposed", "used only through hour, sine/cosine of hour and the peak flag"],
    ["delivery_time_min", "excluded (target)", "this is what we predict"],
    ["cancelled", "excluded", "order outcome, not known when the estimate is shown"],
    ["refund_issued", "excluded", "recorded after the order outcome (leaky on purpose)"],
    ["is_value_outlier", "excluded", "added in Part A; derived from order value with training fences, no extra information"],
    ["prep_time_min", "excluded", "actual kitchen time is only known after the kitchen finishes; restaurant avg_prep_min is used instead"],
    ["rider_load", "kept", "the rider is assigned when the estimate is shown, so the load is known"],
], columns=["column", "decision", "reason"])

out += ["## 2. Features and leakage register", "",
        "`build_features(df, freq_counts)` (in `src/features.py`) joins restaurants.csv, extracts hour and a "
        "peak flag (19 to 21), encodes the hour with sine and cosine, frequency-encodes restaurant_id from "
        "training-set counts, and adds an interaction (distance_km x rain indicator) and a binned feature "
        f"(distance band with cuts at {2.0} and {5.0} km, plus an 'unknown' band for missing distance). "
        "It is the first step of every saved pipeline via `FunctionTransformer(build_features, "
        "kw_args={'freq_counts': freq_counts})`, so the counts travel inside the pickled pipeline. "
        "The counts use no target, so computing them once on the whole training set is acceptable. "
        "Imputation, scaling and one-hot encoding (unknown categories ignored) are fitted on training data only.", "",
        f"Linear-family models use `OneHotEncoder(drop='first')`. Design matrix (with intercept) rank = {rank}; "
        f"columns + intercept = {Xd.shape[1] + 1}; they are equal, so it has full column rank.", "",
        md_table(leak), ""]

# ============ Task 3: linear regression and kNN ============
record("LinearRegression", make_pipeline(LinearRegression(), freq, linear=True),
       {"model": "LinearRegression"}, "baseline linear model")

prep = lin.named_steps["prep"]
names = prep.get_feature_names_out()
coef = lin.named_steps["model"].coef_
scale = prep.named_transformers_["num"].named_steps["scale"].scale_
enc = prep.named_transformers_["cat"].named_steps["onehot"]
baseline_cat = {c: cats[i] for c, cats, i in zip(CAT_COLS, enc.categories_, enc.drop_idx_)}

rows = []
for i in np.argsort(-np.abs(coef))[:3]:
    n = names[i]
    if n.startswith("num__"):
        col = n[5:]
        unit = coef[i] / scale[NUM_COLS.index(col)]
        meaning = (f"{coef[i]:+.2f} min per 1 standard deviation of {col} "
                   f"({unit:+.3f} min per original unit)")
    else:
        col = next(c for c in CAT_COLS if n.startswith(f"cat__{c}_"))
        level = n[len(f"cat__{col}_"):]
        meaning = (f"orders with {col} = {level} take {coef[i]:+.2f} min versus the baseline "
                   f"category {col} = {baseline_cat[col]}, other features equal")
    rows.append([n, round(float(coef[i]), 3), meaning])
top3 = pd.DataFrame(rows, columns=["feature", "coefficient", "meaning"])

k_rows = []
for k in range(3, 32, 2):
    s = cross_val_score(make_pipeline(KNeighborsRegressor(n_neighbors=k), freq, linear=False),
                        train, train[TARGET], cv=KFOLD, scoring="neg_root_mean_squared_error")
    k_rows.append([k, float(-s.mean())])
ktab = pd.DataFrame(k_rows, columns=["k", "mean_cv_rmse"])
best_k = int(ktab.loc[ktab.mean_cv_rmse.idxmin(), "k"])
print("Best k:", best_k)
record("KNN", make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, linear=False),
       {"n_neighbors": best_k}, "k chosen by 5-fold CV")

out += ["## 3. Linear regression and kNN", "",
        "### kNN: mean 5-fold CV RMSE for each k (shuffle, seed 42)", "", md_table(ktab), "",
        f"Chosen k = {best_k}.", "",
        "### Linear regression: three largest coefficients (by absolute value)", "",
        "Numeric features are standardised; baseline categories (dropped by `drop='first'`): "
        + ", ".join(f"{c} = {v}" for c, v in baseline_cat.items()) + ".", "",
        md_table(top3), ""]

# ==== NEW SECTIONS AND RUNS GO ABOVE THIS LINE ====

with open(REPORT, "w") as f:
    f.write("\n".join(out) + "\n")
pd.DataFrame(runs).to_csv(LOG, index=False)
print("Report written:", REPORT, "| runs logged:", len(runs))