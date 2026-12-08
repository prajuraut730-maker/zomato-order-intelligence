import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import md_table

np.random.seed(42)
REPORT = "reports/partC_customer_intelligence.md"
CHOSEN_K = 3          # CHECK against the K table printed below; change it if your table argues otherwise
out = ["# Part C: Customer segmentation, anomaly detection and recommendation", ""]

# ============ Tasks 1-2: segmentation, profiles, PCA ============
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(cust[FEATS])
D = cdist(X, X)
rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    lab = km.labels_
    same = lab[:, None] == lab[None, :]
    dunn = D[~same].min() / D[same].max()      # min between-cluster distance / max within-cluster distance
    rows.append([k, km.inertia_, dunn])
ktab = pd.DataFrame(rows, columns=["K", "WCSS", "Dunn index"])
print(ktab.to_string(index=False))
out += ["## 1. K-Means: choosing K", "",
        "Four behavioural columns standardised; K-Means with 10 initialisations, seed 42. The Dunn index is "
        "computed from its definition (minimum distance between points of different clusters divided by the "
        "maximum distance between two points of the same cluster).", "", md_table(ktab), "",
        f"Chosen K = {CHOSEN_K}. (Write your own justification using BOTH columns: where does the WCSS curve "
        "bend, and what does the Dunn index say at that K?)", ""]

km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42).fit(X)
cust["segment"] = km.labels_
prof = cust.groupby("segment")[FEATS].mean()
size = cust["segment"].value_counts().sort_index()
names = {s: f"Segment {s}" for s in prof.index}
actions = {s: "(write one concrete action)" for s in prof.index}
if CHOSEN_K == 3:                               # suggested names; rewrite them in your own words
    p, l = prof["promo_share"].idxmax(), prof["late_night_share"].idxmax()
    if p != l:
        o = [s for s in prof.index if s not in (p, l)][0]
        names[p], actions[p] = "Promo-driven frequent orderers", "Send targeted coupon bundles and loyalty offers"
        names[l], actions[l] = "Late-night big spenders", "Add late-night rider capacity and premium restaurant listings"
        names[o], actions[o] = "Occasional budget users", "Run reactivation nudges to raise order frequency"
ptab = pd.DataFrame({"segment": [names[s] for s in prof.index], "size": size.values})
for c in FEATS:
    ptab[c] = prof[c].values
ptab["action"] = [actions[s] for s in prof.index]
print(ptab.to_string(index=False))

pca = PCA(random_state=42).fit(X)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.argmax(np.cumsum(evr) >= 0.95)) + 1
cent = pca.transform(km.cluster_centers_)[:, :2]
etab = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                     "cumulative": np.cumsum(evr)})
ctab = pd.DataFrame({"segment": [names[s] for s in prof.index], "PC1": cent[:, 0], "PC2": cent[:, 1]})
print("Explained variance:", np.round(evr, 4), "| components for 95%:", n95)
out += ["## 2. Segment profiles and PCA", "",
        "Size and mean of every original (unscaled) feature per segment:", "", md_table(ptab), "",
        "(Check the names and actions against the means in the table and rewrite them in your own words.)", "",
        "PCA on the four standardised features:", "", md_table(etab), "",
        f"Components needed for 95 percent of the variance: **{n95}**. "
        f"Sum of explained-variance ratios = {evr.sum():.6f}.", "",
        "Two-dimensional PCA coordinates of each cluster centroid:", "", md_table(ctab), "",
        "(Write two sentences on a limitation of PCA for these data, for example that it is linear and that "
        "each component mixes the original features, which makes it harder to explain to the business.)", ""]

# ============ Task 3-4: anomaly detection ============
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
AF = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[AF] = orders[AF].fillna(orders[AF].median())
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
present = truth & set(orders["order_id"])
n_truth = len(present)
print(f"Orders: {len(orders)} | injected anomalies present after cleaning: {n_truth} of {len(truth)}")


def score(name, flag):
    flagged = set(orders.loc[flag, "order_id"])
    tp = len(flagged & present)
    prec = tp / len(flagged) if flagged else 0.0
    rec = tp / n_truth
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return [name, len(flagged), tp, prec, rec, f1]


v = orders["order_value_inr"]
z = (v - v.mean()) / v.std(ddof=0)
q1, q3 = v.quantile([0.25, 0.75])
iqr = q3 - q1
iso_rows = []
for c in (0.005, 0.01, 0.02):
    iso = IsolationForest(contamination=c, random_state=42).fit(orders[AF])
    iso_rows.append(score(f"Isolation forest (contamination {c})", iso.predict(orders[AF]) == -1))
cols = ["method", "flagged", "true positives", "precision", "recall", "F1"]
atab = pd.DataFrame([score("(a) z-score |z| > 3 on order_value_inr", (z.abs() > 3).to_numpy()),
                     score("(b) IQR rule on order_value_inr", ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).to_numpy()),
                     iso_rows[1]], columns=cols)
itab = pd.DataFrame(iso_rows, columns=cols)
sk = float(skew(v))
print(atab.to_string(index=False))
print(itab.to_string(index=False))
print(f"Skewness of order_value_inr on these orders: {sk:.3f}")
out += ["## 3. Anomaly detection", "",
        f"Cleaned orders, training and test together ({len(orders):,} rows; missing numeric values filled with the "
        f"median). Scored against `anomaly_truth.csv`: all {n_truth} of the {len(truth)} injected anomalies are present "
        "in the cleaned orders (none was removed by the cleaning rules), so recall is computed against all of them.", "",
        md_table(atab), "",
        "## 4. Sensitivity of the isolation forest", "", md_table(itab), "",
        f"Skewness of order_value_inr (all cleaned orders) = {sk:.3f}.", "",
        "(In at most 120 words: which method you would deploy, judging from your own table, and when a z-score "
        "rule fails (strong skew, masking of the mean and standard deviation by many extreme values) and whether "
        "those conditions are present here.)", ""]

# ============ Task 5: item-based collaborative filtering ============
ia = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(ia) / (U * I)
tr, te = train_test_split(ia, test_size=0.2, random_state=42)
print(f"Interactions {len(ia)} | sparsity {sparsity:.4f} | train {len(tr)} | test {len(te)}")


def fit_cf(r):
    R = np.zeros((U + 1, I + 1))
    M = np.zeros((U + 1, I + 1), dtype=bool)
    R[r.user_id.to_numpy(), r.restaurant_id.to_numpy()] = r.rating.to_numpy()
    M[r.user_id.to_numpy(), r.restaurant_id.to_numpy()] = True
    cnt = M.sum(axis=1)
    umean = np.where(cnt > 0, R.sum(axis=1) / np.maximum(cnt, 1), np.nan)
    Rc = np.where(M, R - np.nan_to_num(umean)[:, None], 0.0)       # mean-centred; unrated = 0
    norms = np.sqrt((Rc ** 2).sum(axis=0))
    den = np.outer(norms, norms)
    S = np.divide(Rc.T @ Rc, den, out=np.zeros_like(den), where=den > 0)
    np.fill_diagonal(S, 0.0)
    return dict(M=M, Rc=Rc, umean=umean, S=S, g=float(r.rating.mean()))


def predict(m, u, i):
    if not m["M"][u].any():
        return m["g"]                                              # no training rating: global mean
    rated = np.flatnonzero(m["M"][u])
    s = m["S"][i, rated]
    pos = s > 0
    if not pos.any():
        return m["umean"][u]                                       # no positive-similarity neighbour
    cand, sims = rated[pos], s[pos]
    order = np.lexsort((cand, -sims))[:10]                         # 10 highest similarity, ties: smaller id
    cand, sims = cand[order], sims[order]
    return m["umean"][u] + (sims * m["Rc"][u, cand]).sum() / np.abs(sims).sum()


m_tr = fit_cf(tr)
y = te.rating.to_numpy(float)
pred_item = np.array([predict(m_tr, u, i) for u, i in zip(te.user_id, te.restaurant_id)])
rmse_global = float(np.sqrt(np.mean((y - m_tr["g"]) ** 2)))
rmse_item = float(np.sqrt(np.mean((y - pred_item) ** 2)))
print(f"Test RMSE: global mean {rmse_global:.4f} | item-based {rmse_item:.4f}")

m_all = fit_cf(ia)                                                  # refit on ALL ratings for the lists
top_rows = []
for u in (1, 2, 3):
    rated = set(ia.loc[ia.user_id == u, "restaurant_id"])
    cands = sorted(((round(float(predict(m_all, u, i)), 6), i) for i in range(1, I + 1) if i not in rated),
                   key=lambda t: (-t[0], t[1]))[:5]
    for rank, (p, i) in enumerate(cands, 1):
        top_rows.append([u, rank, i, p])
    print(f"User {u}: top 5 =", [i for _, i in cands])
toptab = pd.DataFrame(top_rows, columns=["user_id", "rank", "restaurant_id", "predicted rating"])
rtab = pd.DataFrame([["global-mean predictor", rmse_global], ["item-based collaborative filtering", rmse_item]],
                    columns=["predictor", "test RMSE"])
out += ["## 5. Item-based collaborative filtering", "",
        f"- Rating matrix: {U} users x {I} restaurants, {len(ia):,} ratings, **sparsity {sparsity:.4f}**.",
        f"- 20 percent of ratings held out at random (seed 42): {len(tr):,} training, {len(te):,} test.",
        "- Similarities and user means are fitted on the 80 percent training ratings only; each user's ratings are "
        "mean-centred with that user's training mean; item-item cosine similarity uses 0 for unrated entries.",
        "- **Neighbour rule:** for user u and restaurant i, take the restaurants u rated in training that have "
        "positive similarity to i, keep the (at most) 10 most similar (ties: smaller restaurant_id), and predict "
        "u's mean + sum(sim x u's centred rating) / sum(|sim|). With no positive neighbour, predict u's mean; with "
        "no training rating at all, the global training mean.", "",
        md_table(rtab), "",
        "(Say which is lower and give one reason grounded in the sparsity figure.)", "",
        "### Top-5 recommendations (refit on all ratings; restaurants the user already rated are excluded)", "",
        md_table(toptab), ""]

with open(REPORT, "w") as f:
    f.write("\n".join(out) + "\n")
print("Report written:", REPORT)