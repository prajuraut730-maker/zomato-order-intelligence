import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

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

# ============ Task 4: regularisation (exhaustive grid search, 13 log-spaced alphas) ============
ALPHAS = np.logspace(-4, 2, 13)
reg_models = {"Ridge": Ridge(),
              "Lasso": Lasso(max_iter=20000),
              "ElasticNet": ElasticNet(l1_ratio=0.5, max_iter=20000)}
grid_tab = pd.DataFrame({"alpha": [f"{a:.4g}" for a in ALPHAS]})
best_alpha = {}
for name, est in reg_models.items():
    gs = GridSearchCV(make_pipeline(est, freq, linear=True), {"model__alpha": ALPHAS},
                      cv=KFOLD, scoring="neg_root_mean_squared_error")
    gs.fit(train, train[TARGET])
    grid_tab[name + "_cv_rmse"] = -gs.cv_results_["mean_test_score"]
    best_alpha[name] = float(gs.best_params_["model__alpha"])
    print(f"{name}: best alpha = {best_alpha[name]:.4g}")
    record(name, make_pipeline(clone(est).set_params(alpha=best_alpha[name]), freq, linear=True),
           {"alpha": best_alpha[name]}, "alpha chosen by exhaustive grid search (13 values)")

lasso_pipe = make_pipeline(Lasso(alpha=best_alpha["Lasso"], max_iter=20000),
                           freq, linear=True).fit(train, train[TARGET])
lnames = lasso_pipe.named_steps["prep"].get_feature_names_out()
lcoef = lasso_pipe.named_steps["model"].coef_
zeroed = [n for n, c in zip(lnames, lcoef) if c == 0]
print(f"Lasso zeroes {len(zeroed)} of {len(lcoef)} coefficients")

out += ["## 4. Regularisation", "",
        "Penalty strength chosen by exhaustive grid search with 5-fold CV (shuffle, seed 42) over 13 "
        "log-spaced values from 1e-4 to 100 (ElasticNet uses l1_ratio = 0.5). Mean CV RMSE per alpha:", "",
        md_table(grid_tab), "",
        "Chosen alphas: " + ", ".join(f"{k} = {v:.4g}" for k, v in best_alpha.items()) + ".", "",
        f"With the chosen Lasso alpha, **{len(zeroed)} of {len(lcoef)}** coefficients are exactly zero: "
        + (", ".join(zeroed) if zeroed else "none") + ". "
        "A zeroed dummy means that level is no different from its baseline category.", "",
        "**Why Lasso can zero coefficients and Ridge cannot:** (write this in your own words: the L1 "
        "penalty has a sharp corner at zero, so the optimum can land exactly on zero, while the L2 "
        "penalty only shrinks coefficients smoothly towards zero without reaching it.)", ""]

# ============ Task 5: random forest (OOB) and XGBoost (early stopping) ============
rf_pipe = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                              n_jobs=-1, random_state=42), freq, linear=False)
rf_pipe.fit(tr_fit, tr_fit[TARGET])
rf = rf_pipe.named_steps["model"]
oob_r2 = float(rf.oob_score_)
val_r2 = float(r2_score(val[TARGET], rf_pipe.predict(val)))
test_r2_rf = float(r2_score(test[TARGET], rf_pipe.predict(test)))   # reporting figure only
print(f"RF OOB R2 = {oob_r2:.4f} | ETA validation R2 = {val_r2:.4f} | test R2 (reporting) = {test_r2_rf:.4f}")
record("RandomForest", make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
       n_jobs=-1, random_state=42), freq, linear=False),
       {"n_estimators": 200, "min_samples_leaf": 10}, "untuned reference forest")

fnames = [n.split("__", 1)[1] for n in rf_pipe.named_steps["prep"].get_feature_names_out()]
imp = pd.Series(rf.feature_importances_, index=fnames).sort_values(ascending=False).head(5)
Xv = rf_pipe[:-1].transform(val)
pi = permutation_importance(rf, Xv, val[TARGET], n_repeats=5, random_state=42, n_jobs=-1,
                            scoring="neg_root_mean_squared_error")
perm = pd.Series(pi.importances_mean, index=fnames).sort_values(ascending=False).head(5)
imp_tab = pd.DataFrame({"rank": range(1, 6),
                        "impurity_feature": imp.index, "impurity_importance": imp.values,
                        "permutation_feature": perm.index, "permutation_rmse_increase_min": perm.values})

xgb_pipe = make_pipeline(XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4,
                                      subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=50,
                                      random_state=42, n_jobs=-1), freq, linear=False)
pre = xgb_pipe[:-1]
Xtr_x = pre.fit_transform(tr_fit)
Xva_x = pre.transform(val)
xgbm = xgb_pipe.named_steps["model"]
xgbm.fit(Xtr_x, tr_fit[TARGET], eval_set=[(Xva_x, val[TARGET])], verbose=False)
best_it = int(xgbm.best_iteration)
xgb_val_rmse = rmse(val[TARGET], xgbm.predict(Xva_x))
print(f"XGBoost best iteration = {best_it} | validation RMSE = {xgb_val_rmse:.3f}")
# early stopping is used ONLY in the fit above; the cross-validated run has a fixed tree count
record("XGBoost", make_pipeline(XGBRegressor(n_estimators=best_it + 1, learning_rate=0.05, max_depth=4,
       subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1), freq, linear=False),
       {"n_estimators": best_it + 1, "learning_rate": 0.05, "max_depth": 4,
        "subsample": 0.8, "colsample_bytree": 0.8}, "tree count from early stopping on the ETA validation split")

out += ["## 5. Tree ensembles", "",
        "All fits below use the one ETA validation split (80/20 random split of the training set, seed 42).", "",
        "### Random forest (200 trees, min_samples_leaf = 10, fitted on the 80 percent part)", "",
        "| Measure | R-squared |", "|---|---|",
        f"| Out-of-bag | {oob_r2:.4f} |", f"| ETA validation split (20 percent) | {val_r2:.4f} |",
        f"| Test set (reporting figure only) | {test_r2_rf:.4f} |", "",
        "(Write your comparison of the OOB and validation figures in your own words.)", "",
        "### Random forest: five most important features by two methods", "",
        md_table(imp_tab), "",
        "(Permutation importance was measured on the ETA validation split, 5 repeats. Write one sentence "
        "on why the two rankings may disagree, for example impurity importance is computed from training "
        "splits and can favour features with many split points or correlated features, while permutation "
        "importance measures the actual loss in accuracy on held-out data.)", "",
        "### XGBoost with early stopping", "",
        f"Early stopping (patience 50) was evaluated on the same ETA validation split: **best iteration = "
        f"{best_it}**, validation RMSE = {xgb_val_rmse:.3f} min. Early stopping is used only in this fit; "
        "the cross-validated run uses a fixed tree count.", ""]
# ==== NEW SECTIONS AND RUNS GO ABOVE THIS LINE ====

with open(REPORT, "w") as f:
    f.write("\n".join(out) + "\n")
pd.DataFrame(runs).to_csv(LOG, index=False)
print("Report written:", REPORT, "| runs logged:", len(runs))