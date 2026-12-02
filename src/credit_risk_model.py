import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# 1. Load & clean data consistently with Step 2 SQL logic
df = pd.read_csv("loans_raw.csv").drop_duplicates(subset=["applicant_id"], keep="first").copy()

df["clean_income"] = df["annual_income"].clip(upper=350000.0).fillna(60000.0)
df["clean_debt"] = df["monthly_debt"].fillna(0.0)
df["clean_limit"] = df["credit_limit"].replace(0, np.nan).fillna(1000.0)
df["clean_balance"] = df["credit_balance"].fillna(0.0)
df["clean_deposits"] = df["avg_monthly_deposits"].fillna(0.0)
df["clean_months"] = df["months_on_file"].fillna(12.0)
df["clean_delinq"] = df["delinquencies_12m"].fillna(0.0)
df["y"] = df["default_flag"].astype(int)

# Engineered financial ratios
df["dti_ratio"] = (df["clean_debt"] * 12.0) / df["clean_income"]
df["credit_util"] = (df["clean_balance"] / df["clean_limit"]).clip(0.0, 1.5)
est_pmt = df["loan_amount"] / df["loan_term_months"].replace(0, np.nan)
df["deposit_to_pmt"] = (df["clean_deposits"] / est_pmt).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 20.0)

features = [
    "dti_ratio",
    "credit_util",
    "deposit_to_pmt",
    "clean_months",
    "clean_delinq",
    "loan_amount",
]

# 2. Weight of Evidence (WoE) & Information Value (IV) by quartile bins
def calc_woe_iv(data, col, target, bins=4):
    s = data[[col, target]].copy()
    s["bin"] = pd.qcut(s[col], q=bins, duplicates="drop")
    grouped = s.groupby("bin", observed=False)[target].agg(
        total="count",
        bads="sum"
    )
    grouped["goods"] = grouped["total"] - grouped["bads"]
    total_bads = max(grouped["bads"].sum(), 1)
    total_goods = max(grouped["goods"].sum(), 1)

    grouped["dist_bad"] = (grouped["bads"] + 0.5) / (total_bads + 0.5 * len(grouped))
    grouped["dist_good"] = (grouped["goods"] + 0.5) / (total_goods + 0.5 * len(grouped))
    grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
    grouped["iv_contrib"] = (grouped["dist_good"] - grouped["dist_bad"]) * grouped["woe"]
    iv = grouped["iv_contrib"].sum()
    return round(float(iv), 4), grouped[["total", "bads", "goods", "woe", "iv_contrib"]]

iv_summary = []
for feat in features:
    iv_val, _ = calc_woe_iv(df, feat, "y", bins=4)
    strength = (
        "Strong" if iv_val >= 0.30
        else "Medium" if iv_val >= 0.10
        else "Weak"
    )
    iv_summary.append({"feature": feat, "information_value": iv_val, "predictive_power": strength})

iv_df = pd.DataFrame(iv_summary).sort_values("information_value", ascending=False)
print("=== Feature Information Value (IV) Ranking ===")
print(iv_df.to_string(index=False))

# 3. Train/Test Logistic Regression & ROC-AUC / Gini
X = df[features]
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

test_probs = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, test_probs)
gini = 2 * auc - 1

print(f"\nTest ROC-AUC : {auc:.4f}")
print(f"Test Gini    : {gini:.4f}")

# 4. Map predicted default probability to a 300-850 Credit Score
all_probs = model.predict_proba(X)[:, 1]
df["pd_hat"] = all_probs
df["credit_score"] = np.round(850 - 550 * np.power(df["pd_hat"], 0.65)).clip(300, 850).astype(int)

df["score_band"] = pd.cut(
    df["credit_score"],
    bins=[299, 579, 669, 739, 850],
    labels=["Poor (300-579)", "Fair (580-669)", "Good (670-739)", "Excellent (740-850)"]
)

band_report = df.groupby("score_band", observed=False).agg(
    applicants=("y", "count"),
    avg_score=("credit_score", "mean"),
    avg_pd_pct=("pd_hat", lambda s: round(s.mean() * 100, 2)),
    actual_default_pct=("y", lambda s: round(s.mean() * 100, 2)),
)
print("\n=== Scorecard Bands vs. Actual Default Rate ===")
print(band_report.to_string())