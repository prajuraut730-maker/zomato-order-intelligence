import numpy as np
from src.cleaning import load_raw, clean_orders, check_cleaned

np.random.seed(42)

raw = load_raw()
log = []
clean = clean_orders(raw, log)
check_cleaned(clean)
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

lines = ["# Part A: Data audit", "", "## Cleaning-step log", "",
         "| Step | Rows | Missing cells |", "|---|---|---|"]
for step, rows, miss in log:
    lines.append(f"| {step} | {rows:,} | {miss:,} |")
    print(f"{step:32s} rows={rows:,} missing={miss:,}")

with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(lines) + "\n")