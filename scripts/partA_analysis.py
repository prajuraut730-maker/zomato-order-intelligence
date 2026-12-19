import numpy as np
import pandas as pd
from scipy import stats
from src.cleaning import load_raw, clean_orders

np.random.seed(42)
REPORT = "reports/partA_data_audit.md"
MARKER = "## Task 5"
out = []


def md(df):
    cols = " | ".join(str(c) for c in df.columns)
    lines = ["| " + cols + " |", "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        cells = [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------- Task 5: merge (training set only) ----------------
tr = pd.read_csv("data/train_imputed.csv")
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])  # orders already has city
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] == "both").all(), "unmatched restaurant"
assert (m["_merge_customer"] == "both").all(), "unmatched customer"
print("Merge OK, rows:", len(m), "| left_only rows: 0")

t_a = (m.groupby(["city", "weather"])
        .agg(mean_delivery_min=("delivery_time_min", "mean"),
             orders=("order_id", "count"),
             cancel_rate=("cancelled", "mean")).reset_index())
t_b = (m.groupby("city")["delivery_time_min"]
        .apply(lambda s: (s > 60).mean() * 100)
        .rename("pct_over_60_min").reset_index())

out += [MARKER + ": Merge (training set) and pandas tables", "",
        "Imputed training data left-joined to restaurants.csv and customers.csv "
        "(indicators `_merge_restaurant`, `_merge_customer`; no left_only rows).", "",
        "### Mean delivery time, orders and cancellation rate by city and weather", "",
        md(t_a), "", "### Share of orders with delivery_time_min above 60, by city", "", md(t_b), ""]

# ---------------- Task 6: NumPy exercise ----------------
y = m["delivery_time_min"].to_numpy(dtype=float)
c = m["city"].to_numpy().astype(str)
w = m["weather"].to_numpy().astype(str)
cities = np.unique(c)
weathers = np.array(["clear", "rain", "heavy_rain"])

cm = c[:, None] == cities[None, :]      # (n, 5) boolean mask
wm = w[:, None] == weathers[None, :]    # (n, 3) boolean mask
over = y > 60
pct_np = (cm & over[:, None]).sum(axis=0) / cm.sum(axis=0) * 100
cmf, wmf = cm.astype(float), wm.astype(float)
mat_np = (cmf.T @ (wmf * y[:, None])) / (cmf.T @ wmf)       # 5 x 3

pct_pd = t_b.set_index("city")["pct_over_60_min"].reindex(cities).to_numpy()
mat_pd = (m.pivot_table(index="city", columns="weather", values="delivery_time_min",
                        aggfunc="mean").reindex(index=cities, columns=weathers).to_numpy())
d1 = float(np.abs(pct_np - pct_pd).max())
d2 = float(np.abs(mat_np - mat_pd).max())
assert d1 < 1e-6 and d2 < 1e-6
print(f"NumPy vs pandas max abs difference: pct {d1:.2e}, matrix {d2:.2e}")

mat_df = pd.DataFrame(mat_np, index=pd.Index(cities, name="city"), columns=weathers).reset_index()
pct_df = pd.DataFrame({"city": cities, "pct_over_60_min_numpy": pct_np})
out += ["## Task 6: NumPy exercise", "",
        "Computed with Boolean masks and matrix products, no row loops.", "",
        md(pct_df), "", "5 by 3 matrix of mean delivery time (city by weather):", "", md(mat_df), "",
        f"Maximum absolute difference from the pandas tables: percentage {d1:.2e}, "
        f"matrix {d2:.2e} (both below 1e-6).", ""]

# ---------------- Task 7: EDA (training set) ----------------
sk = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_before": [stats.skew(m.delivery_time_min), stats.skew(m.order_value_inr)],
    "skew_after_log1p": [stats.skew(np.log1p(m.delivery_time_min)),
                         stats.skew(np.log1p(m.order_value_inr))]})
num = m.select_dtypes("number").drop(columns=[
    "order_id", "customer_id", "restaurant_id", "delivery_time_min",
    "cancelled", "refund_issued"])
corr = num.corrwith(m["delivery_time_min"])
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
top3_df = pd.DataFrame({"feature": top3.index, "pearson_r": top3.values})

raw = load_raw()
dd = raw.drop_duplicates()
clean = clean_orders(raw)
std_city = (dd["city"].str.strip().str.title().replace({"Bangalore": "Bengaluru"}))
miss_cells = int(dd[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())
na_text = int((dd["weather"] == "NA").sum())
impossible = int(((dd["items"] == 0) | (dd["distance_km"] < 0)).sum())
slash_dates = int(dd["order_ts"].astype(str).str.contains("/").sum())
city_bad = int((std_city != dd["city"]).sum())
text_vals = int(dd["order_value_inr"].astype(str).str.contains("INR").sum())
outside = int(((clean.order_ts < "2026-01-01 00:00") | (clean.order_ts > "2026-04-30 23:59")).sum())
dq = pd.DataFrame([
    ["accuracy", "impossible item counts (0) and negative distances (-1)", impossible, "step 4"],
    ["completeness", f"missing values in 4 columns ({miss_cells + na_text} cells: {miss_cells} empty plus {na_text} text NA)", miss_cells + na_text, "step 2 (NA to missing), imputation"],
    ["consistency", "two date formats (DD/MM/YYYY rows)", slash_dates, "step 3"],
    ["consistency", "city case, spaces and Bangalore spelling", city_bad, "step 2"],
    ["consistency", "order value stored as text (INR 1,240)", text_vals, "step 3"],
    ["timeliness", "timestamps outside 2026-01-01 to 2026-04-30", outside, "none needed"],
], columns=["dimension", "defect found", "affected_rows", "fixed by"])

out += ["## Task 7: Exploratory analysis (training set)", "",
        "### Skewness before and after log1p transform", "", md(sk), "",
        "### Three features most correlated with delivery_time_min", "",
        "(IDs, the target and the outcome columns cancelled and refund_issued excluded.)", "",
        md(top3_df), "", "### Data-quality table (counts on the de-duplicated raw file)", "", md(dq), ""]

# ---------------- Task 8: hypothesis tests (imputed training set) ----------------
out += ["## Task 8: Hypothesis tests (alpha = 0.05, imputed training set)", ""]
ALPHA = 0.05
clear = m.loc[m.weather == "clear", "delivery_time_min"].sample(500, random_state=42)
rain = m.loc[m.weather == "rain", "delivery_time_min"].sample(500, random_state=42)
sh_c, sh_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sh_c.pvalue > ALPHA and sh_r.pvalue > ALPHA
if normal:
    res = stats.ttest_ind(clear, rain, equal_var=False)
    name = "Welch two-sample t-test"
else:
    res = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    name = "Mann-Whitney U test"
out += ["### Test 1: clear vs rain mean delivery time", "",
        f"- Shapiro-Wilk (500 rows each): clear W={sh_c.statistic:.4f}, p={sh_c.pvalue:.3g}; "
        f"rain W={sh_r.statistic:.4f}, p={sh_r.pvalue:.3g}.",
        f"- Both normal? {normal}. Test chosen: {name} (because normality was "
        f"{'not rejected' if normal else 'rejected for at least one group'}).",
        "- H0: delivery times in clear and rain weather have the same distribution (mean).",
        "- H1: they differ.",
        f"- Statistic = {res.statistic:.4f}, p-value = {res.pvalue:.3g}, alpha = {ALPHA}.",
        f"- Means: clear {clear.mean():.2f} min, rain {rain.mean():.2f} min.",
        "- Decision: " + ("Reject H0: rain changes delivery time, so ETAs must account for weather."
                          if res.pvalue < ALPHA else
                          "Do not reject H0: no evidence that rain changes delivery time."), "",
        "- Type I error: concluding rain changes delivery time when it really does not "
        "(we add a pointless weather adjustment). Type II error: missing a real rain delay "
        "(customers get ETAs that are too optimistic in rain).", ""]

groups = [g["delivery_time_min"].to_numpy() for _, g in m.groupby("city")]
if normal:
    res2 = stats.f_oneway(*groups); name2 = "one-way ANOVA"
else:
    res2 = stats.kruskal(*groups); name2 = "Kruskal-Wallis test"
city_means = m.groupby("city")["delivery_time_min"].mean().round(2).to_dict()
out += ["### Test 2: delivery time across the five cities", "",
        f"- Test: {name2} (chosen from the normality result of test 1).",
        "- H0: mean (distribution of) delivery time is equal in all five cities.",
        "- H1: at least one city differs.",
        f"- Statistic = {res2.statistic:.4f}, p-value = {res2.pvalue:.3g}, alpha = {ALPHA}.",
        f"- City means: {city_means}.",
        "- Decision: " + ("Reject H0: cities differ, so a city-level adjustment may be needed."
                          if res2.pvalue < ALPHA else
                          "Do not reject H0: no evidence of city differences, so one "
                          "ETA model for all cities is reasonable."), ""]

obs = pd.crosstab(m["payment_mode"], m["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
out += ["### Test 3: payment_mode vs cancelled (chi-square test of independence)", "",
        "- H0: payment_mode and cancelled are independent.",
        "- H1: they are associated.",
        f"- Chi-square = {chi2:.4f}, dof = {dof}, p-value = {p3:.3g}, alpha = {ALPHA}.",
        "", "Observed frequencies:", "", md(obs.reset_index()), "",
        "Expected frequencies:", "", md(exp_df.reset_index()), "",
        "- Decision: " + ("Reject H0: cancellation rates differ by payment mode."
                          if p3 < ALPHA else "Do not reject H0: no evidence of association."),
        "- Note: an association does not prove that payment mode causes cancellation, "
        "because other factors (such as cash on delivery orders being larger or riskier) "
        "can drive both.", ""]

x = m["delivery_time_min"]
n, mean, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
out += ["### Test 4: 95% confidence interval of mean delivery time", "",
        f"- n = {n}, mean = {mean:.3f}, s = {s:.3f}.",
        f"- 95% CI = {mean:.3f} +/- 1.96 * {s:.3f} / sqrt({n}) = [{mean - half:.3f}, {mean + half:.3f}] minutes.",
        "- Interpretation: if we repeated the sampling many times, about 95% of such intervals "
        "would contain the true mean; it does not mean there is a 95% chance the true mean "
        "lies in this one interval.", ""]

base = open(REPORT).read().split("\n" + MARKER)[0].rstrip("\n")
with open(REPORT, "w") as f:
    f.write(base + "\n\n" + "\n".join(out) + "\n")
print("Report updated:", REPORT)
