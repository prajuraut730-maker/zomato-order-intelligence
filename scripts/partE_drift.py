import pandas as pd

from mlops.drift import compare, shifted_copy
from src.utils import md_table, write_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
ref, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
print("Missing weather: reference", int(ref.weather.isna().sum()), "of", len(ref),
      "| test", int(test.weather.isna().sum()), "of", len(test))

t_a = compare(ref, test)
shifted, target, before, relabelled = shifted_copy(test)
t_b = compare(ref, shifted)
print(t_a.to_string(index=False))
print(t_b.to_string(index=False))
print(f"Shifted copy: heavy_rain {before} -> {target} of {len(shifted)} rows ({relabelled} relabelled)")

assert t_a["PSI"].max() <= 0.2, "unshifted comparison shows PSI above 0.2"
assert t_b.loc[t_b.feature == "distance_km", "PSI"].iloc[0] > 0.2, "shifted distance_km not flagged"
print("Checks passed: unshifted max PSI", round(t_a["PSI"].max(), 4), "| shifted distance_km PSI",
      round(t_b.loc[t_b.feature == "distance_km", "PSI"].iloc[0], 4))

text = ["## Drift detection", "",
        f"Reference = `data/train.csv` ({len(ref):,} rows). KS test and PSI (10 bins on reference quantiles, duplicate "
        "edges dropped, 1e-4 added to empty bins; missing values ignored for numeric features; for weather, "
        "'missing' is its own category). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. "
        "prep_time_min is monitored as a data input but is not a model feature (see the leakage register).", "",
        f"### (a) Reference vs data/test.csv ({len(test):,} rows)", "", md_table(t_a), "",
        f"### (b) Reference vs shifted test copy (distance_km + 4; heavy_rain raised from {before} to {target} of "
        f"{len(shifted):,} rows, {relabelled} rows relabelled with seed 42)", "", md_table(t_b), "",
        "(Write your two-sentence retraining rule here, in your own words: which PSI level triggers a "
        "review and which triggers retraining, and what else you would check before retraining.)", ""]
write_section(REPORT, "drift", "\n".join(text))
print("Section written to", REPORT)