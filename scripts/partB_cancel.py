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

# ==== NEW SECTIONS GO ABOVE THIS LINE ====

with open(REPORT, "w") as f:
    f.write("\n".join(out) + "\n")
print("Report written:", REPORT)