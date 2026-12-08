import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.features import (CAT_COLS, NUM_COLS, build_features, get_freq_counts, load_split,
                          make_pipeline, make_preprocessor)
from src.utils import md_table
import json
import os
import joblib
import shap
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text
from src.utils import sha256_file

np.random.seed(42)
TARGET = "cancelled"
REPORT = "reports/partB_cancel_risk.md"
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # same folds for every approach

train, test = load_split()
freq = get_freq_counts(train)
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
out = ["# Part B, Stage 2: Cancellation-risk classifier", ""]

# ============ Task 9: framing and imbalance diagnostics ============
pos_tr, pos_te = int(y_tr.sum()), int(y_te.sum())
rate_tr, rate_te = y_tr.mean(), y_te.mean()
dummy_acc = 1 - rate_te                      # accuracy of "never cancelled" on the test set
print(f"Train: {len(y_tr) - pos_tr} neg / {pos_tr} pos | Test: {len(y_te) - pos_te} neg / {pos_te} pos")
print(f"Dummy 'never cancelled' test accuracy = {dummy_acc:.4f} | no-skill PR-AUC = {rate_te:.4f}")
counts = pd.DataFrame([["train", len(y_tr), len(y_tr) - pos_tr, pos_tr, rate_tr],
                       ["test", len(y_te), len(y_te) - pos_te, pos_te, rate_te]],
                      columns=["set", "orders", "not_cancelled (0)", "cancelled (1)", "positive_rate"])
out += ["## 9. Framing and imbalance diagnostics", "",
        "- **Positive class:** `cancelled = 1` (the order is cancelled before delivery).",
        "- **Prediction time:** when the order is placed, so only order-time information may be used.", "",
        md_table(counts), "",
        f"- Accuracy of a dummy classifier that always predicts 'never cancelled' (test set): **{dummy_acc:.4f}**.",
        f"- Precision-recall AUC of a no-skill classifier equals the positive rate: **{rate_te:.4f}**.", "",
        "(Write two sentences in your own words: why accuracy and ROC-AUC are poor headline metrics for a "
        "rare event, and why the precision-recall AUC is preferred.)", ""]

# ============ Task 10: leakage audit with evidence ============
def aug(df):
    X = build_features(df, freq)
    X["refund_issued"] = df["refund_issued"].to_numpy()
    X["delivery_time_min"] = df["delivery_time_min"].to_numpy()
    return X

leak_prep = ColumnTransformer([
    ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]),
     NUM_COLS + ["refund_issued", "delivery_time_min"]),
    ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                      ("o", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]),
     CAT_COLS)])
leak_model = Pipeline([("prep", leak_prep), ("lr", LogisticRegression(max_iter=2000))])
leak_model.fit(aug(train), y_tr)
leak_auc = roc_auc_score(y_te, leak_model.predict_proba(aug(test))[:, 1])
print(f"LEAKY logistic regression test ROC-AUC = {leak_auc:.4f}")

leak = pd.DataFrame([
    ["order_id", "excluded", "identifier, no information"],
    ["customer_id", "excluded", "identifier with 1,800 levels"],
    ["restaurant_id", "excluded as raw id", "replaced by frequency encoding and restaurant attributes"],
    ["order_ts", "decomposed", "used only through hour, sine/cosine and the peak flag"],
    ["cancelled", "excluded (target)", "this is what we predict"],
    ["refund_issued", "excluded", "recorded after the order outcome; equals 1 for every cancelled order"],
    ["delivery_time_min", "excluded", "only known after delivery, and cancelled orders may never be delivered"],
    ["is_value_outlier", "excluded", "derived from order value with training fences, adds nothing at order time"],
    ["prep_time_min", "excluded", "actual kitchen time is not known when the order is placed (same decision as the ETA model)"],
    ["rider_load", "kept", "the rider is assigned when the order is placed, so the load is known (same decision as the ETA model)"],
], columns=["column", "decision", "reason"])
out += ["## 10. Leakage audit with evidence", "",
        f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` as features reaches a "
        f"test ROC-AUC of **{leak_auc:.4f}** (a reporting figure). That is far too good to be true: both columns are "
        "recorded after the order outcome, so they are not available at order time. They are removed, and the "
        "leak-free feature set is used for everything that follows.", "",
        "### Leakage register (extended)", "", md_table(leak), ""]

# ============ Task 11: logistic regression, default and class-weighted ============
def metrics_at(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if (tp + fp) else 0.0          # hand computation from the matrix cells
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    assert abs(p - precision_score(y, pred, zero_division=0)) < 1e-12
    assert abs(r - recall_score(y, pred, zero_division=0)) < 1e-12
    assert abs(f - f1_score(y, pred, zero_division=0)) < 1e-12
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), precision=p, recall=r, f1=f), pred

lr_default = make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True).fit(train, y_tr)
lr_weighted = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"),
                            freq, linear=True).fit(train, y_tr)
p_def = lr_default.predict_proba(test)[:, 1]
p_wt = lr_weighted.predict_proba(test)[:, 1]
m_def, pred_def = metrics_at(y_te, p_def)
m_wt, _ = metrics_at(y_te, p_wt)
print("Default LR @0.5:", {k: round(v, 4) for k, v in m_def.items()})
print("Weighted LR @0.5:", {k: round(v, 4) for k, v in m_wt.items()})
print("Hand-computed precision, recall and F1 equal the library values (asserts passed).")

def cm_md(m):
    return md_table(pd.DataFrame([["actual 0", m["tn"], m["fp"]], ["actual 1", m["fn"], m["tp"]]],
                                 columns=["", "predicted 0", "predicted 1"]))

top = np.argsort(-p_def)[:5]
five = pd.DataFrame({"order_id": test["order_id"].to_numpy()[top], "predicted_probability": p_def[top],
                     "class_at_0.5": pred_def[top], "actual": y_te[top]})
met = pd.DataFrame([["default", m_def["precision"], m_def["recall"], m_def["f1"]],
                    ["class_weight=balanced", m_wt["precision"], m_wt["recall"], m_wt["f1"]]],
                   columns=["logistic regression", "precision", "recall", "F1"])
out += ["## 11. Logistic regression (test set, threshold 0.5, reporting figures)", "",
        "### Default settings: confusion matrix", "", cm_md(m_def), "",
        "### Class-weighted (balanced): confusion matrix", "", cm_md(m_wt), "", md_table(met), "",
        "Precision, recall and F1 were also computed by hand from the confusion-matrix cells in code and "
        "asserted equal to the library values (tolerance 1e-12).", "",
        "### Class prediction versus predicted probability (five test orders with the highest default-model probability)", "",
        md_table(five), "",
        "(Write in your own words: the class is just the probability compared with 0.5, so a probability "
        "well above the base rate can still give class 0. What does the default model do with the rare class?)", ""]

# ============ Task 12: five approaches, same stratified folds ============
n_neg, n_pos = int((y_tr == 0).sum()), int((y_tr == 1).sum())
spw = n_neg / n_pos


def smote_pipeline():
    # SMOTE sits inside the imblearn Pipeline: it runs ONLY on each training fold.
    return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
        ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000))])


approaches = {
    "(a) LogReg default": make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True),
    "(b) LogReg class weights": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, linear=True),
    "(c) LogReg + SMOTE (in fold)": smote_pipeline(),
    "(d) RandomForest class weights": make_pipeline(RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42), freq, linear=False),
    "(e) XGBoost scale_pos_weight": make_pipeline(XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=3, scale_pos_weight=spw,
        eval_metric="logloss", random_state=42, n_jobs=-1), freq, linear=False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0),
           "recall": make_scorer(recall_score, zero_division=0),
           "f1": make_scorer(f1_score, zero_division=0),
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in approaches.items():
    cv = cross_validate(pipe, train, y_tr, cv=SKF, scoring=scoring, n_jobs=1)
    rows.append([name] + [cv[f"test_{k}"].mean() for k in ["precision", "recall", "f1", "pr_auc", "roc_auc"]]
                + [cv["test_pr_auc"].std()])
    print(f"{name}: PR-AUC {rows[-1][4]:.4f} (+/-{rows[-1][6]:.4f}) recall {rows[-1][2]:.3f} precision {rows[-1][1]:.3f}")
cv_tab = pd.DataFrame(rows, columns=["approach", "precision", "recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC fold SD"])
order = cv_tab.sort_values("PR-AUC", ascending=False).reset_index(drop=True)
best_name = order.loc[0, "approach"]
gap = order.loc[0, "PR-AUC"] - order.loc[1, "PR-AUC"]
near_tie = gap < order.loc[0, "PR-AUC fold SD"]
print(f"Best by mean CV PR-AUC: {best_name}; gap to second = {gap:.4f}; near-tie = {near_tie}")

out += ["## 12. Resampling inside the validation loop", "",
        "Stratified 5-fold cross-validation on the training set (shuffle=True, random_state=42), the same folds for "
        "every approach. Approach (c) uses an `imblearn.pipeline.Pipeline` "
        "(`build_features` -> preprocessing -> `SMOTE(random_state=42)` -> logistic regression), so the oversampling "
        "is applied only to the training part of each fold; validation folds and the test set are never oversampled. "
        f"XGBoost uses `scale_pos_weight` = {n_neg} / {n_pos} = {spw:.2f}.", "",
        md_table(cv_tab), "",
        f"**Best approach by mean cross-validated PR-AUC: {best_name}** "
        f"(gap to the runner-up {gap:.4f}, fold standard deviation of the best {order.loc[0, 'PR-AUC fold SD']:.4f}).",
        ("The gap is **smaller than one fold standard deviation, so this is a near-tie**; the stated criterion "
         "still decides." if near_tie else "The gap is larger than one fold standard deviation, so it is a clear win."), "",
        "(Write in your own words which approach you pick, how the options compare on recall versus precision, "
        "and why PR-AUC is the pick criterion.)", ""]
# ============ Task 13: decision tree, pruning, hand-computed Gini ============
def pr_auc(y, p):
    return float(average_precision_score(y, p))

tree_full = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=42), freq, linear=False).fit(train, y_tr)
tree_pruned = make_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=40,
                                                   random_state=42), freq, linear=False).fit(train, y_tr)
rows = []
for nm, t in [("unpruned (no depth limit)", tree_full), ("pruned (max_depth=4, min_samples_leaf=40)", tree_pruned)]:
    a, b = pr_auc(y_tr, t.predict_proba(train)[:, 1]), pr_auc(y_te, t.predict_proba(test)[:, 1])
    rows.append([nm, t.named_steps["model"].get_depth(), a, b, a - b])
tree_tab = pd.DataFrame(rows, columns=["tree", "depth", "train PR-AUC", "test PR-AUC", "train-test gap"])
print(tree_tab.to_string(index=False))

p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)                    # 1 - sum of squared class proportions
gini_lib = float(tree_pruned.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Root Gini by hand = {gini_hand:.10f} | library = {gini_lib:.10f} (assert passed)")
tnames = [n.split("__", 1)[1] for n in tree_pruned.named_steps["prep"].get_feature_names_out()]
rules = export_text(tree_pruned.named_steps["model"], feature_names=tnames, max_depth=4)

out += ["## 13. Interpretable tree and pruning", "", md_table(tree_tab), "",
        f"Root Gini impurity by hand: 1 - ({1 - p1:.6f}^2 + {p1:.6f}^2) = {gini_hand:.10f}; library root "
        f"impurity = {gini_lib:.10f}; assertion within 1e-9 passed.", "",
        "(Write in your own words how pruning changed the train-test gap and why.)", "",
        "### Pruned tree rules (depth at most 4)", "", "```", rules, "```", ""]

# ============ Task 14: threshold by business cost (out-of-fold, training set only) ============
FN_COST, FP_COST = 120, 15
assert best_name.startswith("(e)"), "this block assumes the XGBoost approach won; tell your mentor/assistant"
chosen = approaches[best_name]

def cost_per_1000(y, pred):
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000

oof = cross_val_predict(clone(chosen), train, y_tr, cv=SKF, method="predict_proba")[:, 1]
thrs = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = np.array([cost_per_1000(y_tr, (oof >= t).astype(int)) for t in thrs])
best_thr = float(thrs[int(np.argmin(costs))])                # lowest cost; ties -> lowest threshold
print(f"Chosen threshold (lowest out-of-fold cost) = {best_thr:.2f} | cost {costs.min():.1f} INR per 1,000 orders")

final_pipe = clone(chosen).fit(train, y_tr)
p_te = final_pipe.predict_proba(test)[:, 1]
res_rows = []
for label, thr in [(f"chosen threshold {best_thr:.2f}", best_thr), ("default 0.50", 0.5)]:
    pred = (p_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    res_rows.append([label, cost_per_1000(y_te, pred), tp / (tp + fn), tp / (tp + fp) if (tp + fp) else 0.0,
                     int(tn), int(fp), int(fn), int(tp)])
thr_tab = pd.DataFrame(res_rows, columns=["threshold", "cost INR per 1,000 orders", "recall", "precision",
                                          "TN", "FP", "FN", "TP"])
print(thr_tab.to_string(index=False))
os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_thr, "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST,
               "chosen_on": "training out-of-fold predictions", "model": best_name}, f, indent=1)

sweep = pd.DataFrame({"threshold": thrs, "cost per 1,000 orders": costs})
out += ["## 14. Threshold tuning by business cost", "",
        f"Costs: a missed cancellation (false negative) costs INR {FN_COST}; a flag on an order that would have "
        f"been completed (false positive) costs INR {FP_COST}. Cost per 1,000 orders = "
        f"({FN_COST} x FN + {FP_COST} x FP) / orders x 1,000. Out-of-fold probabilities of the chosen approach "
        f"({best_name}) on the **training set** were swept from 0.05 to 0.95 in steps of 0.01.", "",
        f"**Chosen threshold: {best_thr:.2f}** (saved in `models/cancel_threshold.json`). "
        "It was chosen on training out-of-fold predictions only.", "",
        "Test-set results at the fixed threshold and at 0.5:", "", md_table(thr_tab), "",
        "Every 5th threshold of the sweep (the full sweep is computed by the script):", "",
        md_table(sweep.iloc[::5]), "",
        "(Write in your own words what the cost table says: how much the cost-based threshold saves compared with 0.5.)", ""]

# ============ Task 15: SHAP (tree explainer on the XGBoost model) ============
xgb_model = final_pipe.named_steps["model"]
assert isinstance(xgb_model, XGBClassifier)
Xte = final_pipe[:-1].transform(test)
fn_ = [n.split("__", 1)[1] for n in final_pipe.named_steps["prep"].get_feature_names_out()]
expl = shap.TreeExplainer(xgb_model)
sv = np.asarray(expl.shap_values(Xte))
base = float(np.ravel(expl.expected_value)[0])
margin = xgb_model.predict(Xte, output_margin=True)          # raw log-odds output, not the probability
g = pd.Series(np.abs(sv).mean(axis=0), index=fn_).sort_values(ascending=False).head(5)
glob = pd.DataFrame({"rank": range(1, 6), "feature": g.index, "mean |SHAP| (log-odds)": g.values})

idx = {"highest predicted risk": int(np.argmax(p_te)),
       "near the median": int(np.argmin(np.abs(p_te - np.median(p_te)))),
       "lowest predicted risk": int(np.argmin(p_te))}
shap_rows, shap_notes = [], []
for label, i in idx.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, f"SHAP additivity failed for {label}"
    top3 = np.argsort(-np.abs(sv[i]))[:3]
    contrib = "; ".join(f"{fn_[j]} {sv[i][j]:+.3f}" for j in top3)
    shap_rows.append([label, int(test['order_id'].iloc[i]), p_te[i], base, contrib, margin[i]])
    shap_notes.append(f"- **{label}** (order {int(test['order_id'].iloc[i])}, probability {p_te[i]:.3f}): "
                      f"main drivers are {contrib}. (Write your own one-sentence reading for an operations manager.)")
    print(f"SHAP additivity OK for '{label}': base {base:.4f} + sum {sv[i].sum():.4f} = {total:.4f} vs margin {margin[i]:.4f}")
shap_tab = pd.DataFrame(shap_rows, columns=["order", "order_id", "predicted probability", "base value",
                                            "top 3 contributions (log-odds)", "raw margin"])
out += ["## 15. Explanation with SHAP", "",
        "SHAP values from `shap.TreeExplainer` on the XGBoost model, computed on the test orders. For XGBoost the "
        "raw output is the log-odds margin (`predict(X, output_margin=True)`), so the check is: base value + sum of "
        "SHAP values = margin, within 1e-4. It passed for all three orders.", "",
        "### Global importance: five features with the highest mean absolute SHAP value", "", md_table(glob), "",
        "### Three test orders", "", md_table(shap_tab), ""] + shap_notes + [""]

# ============ Task 16: save the artefacts ============
joblib.dump(final_pipe, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
sha = sha256_file("models/cancel_pipeline.joblib")
assert size_mb < 25
assert joblib.load("models/cancel_pipeline.joblib").steps[0][0] == "features"
print(f"Saved models/cancel_pipeline.joblib: {size_mb:.2f} MB | SHA-256 {sha}")
out += ["## 16. Saved artefacts", "",
        f"- `models/cancel_pipeline.joblib` ({size_mb:.2f} MB; first step `build_features`); SHA-256 `{sha}`.",
        "- `models/cancel_threshold.json` holds the cost-chosen threshold.",
        "- Security note: never load a pickled model from an untrusted source.", ""]
# ==== NEW SECTIONS GO ABOVE THIS LINE ====

with open(REPORT, "w") as f:
    f.write("\n".join(out) + "\n")
print("Report written:", REPORT)