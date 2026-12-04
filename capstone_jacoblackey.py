"""
ISM2411 Capstone — Finance Dataset Analysis
Author: Jacob Lackey
Date: December 6, 2026
Business Questions:
  1. How much profit does the bank make on its loans?
  2. Are larger loans associated with higher default rates?
  3. How do lower credit scores affect the chances of a loan being paid back?
AI Disclosure: Used ChatGPT for assistance with understanding, debugging, and organizing code.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
original_dates = df["Application Date"].copy()
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
# ── 2. CLEAN ──────────────────────────────────────────────────
# DATA QUALITY OBSERVATIONS:
# 1. There are 5,000 rows and 11 columns.
# 2. There are 30 missing application dates.
# 3. There are 128 missing regions.
# 4. There are 91 missing credit scores.
# 5. Loan Amount and Profit are stored as strings.
# 6. Application dates appear in different formats.
# 7. Some industry names have extra spaces and spelling mistakes.
# 8. There are 40 duplicate rows.
# 9. The Employees column contains an impossible value of 9999.
# 10. Profit contains negative values representing losses.
# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())
# Inspect industry categories
print("\nIndustry categories:")
print(df["Industry"].value_counts())
# Step 1: Remove duplicate rows
# Reason: Duplicate records could cause inaccurate financial analysis.
df = df.drop_duplicates()
print("\nDataset after removing duplicates:")
print(df.shape)
# Step 2: Fix missing Regions
# Reason: Using Unknown preserves records without inventing information.
df["Region"] = df["Region"].fillna("Unknown")
print("\nMissing values after fixing Regions:")
print(df.isnull().sum())
# Step 3: Fix missing Credit Scores
# Reason: The median provides a reasonable replacement without
# being heavily influenced by extreme credit scores.
median_score = df["Credit Score"].median()
df["Credit Score"] = df["Credit Score"].fillna(median_score)
print("\nMissing Credit Scores:")
print(df["Credit Score"].isnull().sum())
# Step 4: Standardize Application Dates
# Reason: Consistent dates allow chronological analysis.
df["Application Date"] = pd.to_datetime(
    df["Application Date"],
    format="mixed",
    errors="coerce"
)
print("\nMissing Application Dates:")
print(df["Application Date"].isnull().sum())
# Inspect dates that could not be converted
print("\nRows with missing Application Dates:")
print(original_dates[
    pd.to_datetime(
        original_dates,
        format="mixed",
        errors="coerce"
    ).isnull()
].value_counts(dropna=False))
# Inspect Application Date examples
print("\nApplication Date examples:")
print(df["Application Date"].head(20))
# Step 5: Clean Industry names
# Reason: Standardizing spelling and capitalization prevents
# the same industry from appearing as multiple categories.
df["Industry"] = df["Industry"].str.strip().str.title()
df["Industry"] = df["Industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})
print("\nCleaned Industry Categories:")
print(df["Industry"].value_counts())
# Step 6: Convert Loan Amount and Profit to numeric
# Reason: Numeric values are necessary for financial calculations.
df["Loan Amount"] = pd.to_numeric(
    df["Loan Amount"].replace(r"[$,]", "", regex=True),
    errors="coerce"
)
df["Profit"] = pd.to_numeric(
    df["Profit"].replace(r"[$,]", "", regex=True),
    errors="coerce"
)
print("\nUpdated Data Types:")
print(df[["Loan Amount", "Profit"]].dtypes)
# Step 7: Investigate impossible Employees values

# Reason: An employee count of 9999 may represent an incorrect entry.

print("\nEmployees value counts:")

print(df["Employees"].value_counts().sort_index())

print("\nRows with Employees equal to 9999:")

print(df[df["Employees"] == 9999])

# Step 8: Remove impossible Employees values

# Reason: 9999 is an unrealistic employee count and appears

# to be an incorrect placeholder value.

df = df[df["Employees"] != 9999]

print("\nDataset after removing impossible Employees values:")

print(df.shape)

# Step 9: Inspect negative Profit values

# Reason: Negative profit may represent legitimate business losses.

print("\nNegative Profit values:")

print(df[df["Profit"] < 0]["Profit"].describe())
# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Create application month and year for financial trend analysis.
df["Application Month"] = df["Application Date"].dt.month
df["Application Year"] = df["Application Date"].dt.year
# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive Statistics:")
print(df.describe())
print("\nAverage Loan Amount:")
print(df["Loan Amount"].mean())
print("\nAverage Profit:")
print(df["Profit"].mean())
print("\nProfit by Region:")
print(df.groupby("Region")["Profit"].sum().sort_values(ascending=False))
print("\nLoan Applications by Industry:")
print(df["Industry"].value_counts())
print("\nProfit by Loan Status:")
print(df.groupby("Loan Status")["Profit"].agg(
    ["count", "mean", "sum"]))
print("\nAverage Loan Amount by Loan Status:")
print(df.groupby("Loan Status")["Loan Amount"].mean())
# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How much profit does the bank make on its loans?
order = ["Paid Off", "Current", "Late", "Default"]
profit_by_status = (
    df.groupby("Loan Status")["Profit"]
    .sum()
    .reindex(order) / 1e6
)
net = df["Profit"].sum() / 1e6
print("\nBUSINESS QUESTION 1: BANK PROFITABILITY")
print(profit_by_status)
print(f"Net Profit/Loss: ${net:.2f} million")
vals = list(profit_by_status.values) + [net]
labs = order + ["Net Total"]
cols = [
    "#2e7d32" if v >= 0 else "#c0392b"
    for v in profit_by_status.values
] + ["#1f4e79"]
plt.figure(figsize=(9, 5.5))
plt.bar(labs, vals, color=cols)
plt.axhline(0, color="black", lw=0.8)
for i, v in enumerate(vals):
    plt.text(
        i,
        v + (0.1 if v >= 0 else -0.35),
        f"${v:,.2f}M",
        ha="center"
    )
plt.title(f"Bank Profit by Loan Status (Net: ${net:,.2f}M)")
plt.xlabel("Loan Status")
plt.ylabel("Total Profit ($ millions)")
plt.tight_layout()
plt.savefig(
    "charts/01_profit_by_loan_status.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()
# Finding:
# Defaulted loans generated approximately $27.1M in losses,
# outweighing profits from the other loan statuses.
# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Are larger loans associated with higher default rates?
# Identify defaulted loans.
df["Default"] = (
    df["Loan Status"].astype(str).str.strip().str.lower() == "default"
)
# Divide loans into five size categories.
bins = [
    0,
    50_000,
    100_000,
    250_000,
    500_000,
    float("inf")
]
labels = [
    "<$50K",
    "$50K–100K",
    "$100K–250K",
    "$250K–500K",
    "$500K+"
]
df["Size Band"] = pd.cut(
    df["Loan Amount"],
    bins=bins,
    labels=labels,
    right=False
)
# Calculate default rates.
size_rates = (
    df.groupby("Size Band", observed=True)["Default"].mean() * 100
)
print("\nBUSINESS QUESTION 2: LOAN SIZE AND DEFAULT RATES")
print(size_rates)
# Create chart.
plt.figure(figsize=(9, 5.5))
plt.bar(
    size_rates.index.astype(str),
    size_rates.values,
    color="#1f4e79"
)
for i, v in enumerate(size_rates.values):
    plt.text(
        i,
        v + 0.2,
        f"{v:.1f}%",
        ha="center"
    )
plt.title("Default Rate by Loan Size")
plt.xlabel("Loan Amount")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig(
    "charts/02_default_rate_by_loan_size.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()
# Finding:
# Compare default rates across loan size categories to determine
# whether larger loans are associated with higher default rates.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# How do lower credit scores affect the chances of a loan being paid back?
# Analyze resolved loans only (Paid Off or Default).
# Current and Late loans do not have a final outcome yet.
resolved = df.dropna(subset=["Credit Score"])
resolved = resolved[
    resolved["Loan Status"].isin(["Paid Off", "Default"])
].copy()
# Divide credit scores into categories.
resolved["Score Band"] = pd.cut(
    resolved["Credit Score"],
    bins=[0, 600, 650, 700, 750, 851],
    labels=["<600", "600–649", "650–699", "700–749", "750+"],
    right=False
)
# Calculate repayment rates.
repay = resolved.groupby(
    "Score Band",
    observed=True
)["Loan Status"].agg(
    lambda x: (x == "Paid Off").mean() * 100
)
print("\nBUSINESS QUESTION 3: CREDIT SCORE AND LOAN REPAYMENT")
print(repay)
# Create chart.
plt.figure(figsize=(9, 5.5))
plt.bar(
    repay.index.astype(str),
    repay.values,
    color="#1f4e79"
)
# Add percentage labels.
for i, v in enumerate(repay.values):
    plt.text(
        i,
        v + 1,
        f"{v:.1f}%",
        ha="center"
    )
plt.ylim(0, 100)
plt.title("Chance a Resolved Loan Is Paid Back by Credit Score")
plt.xlabel("Credit Score")
plt.ylabel("Repayment Rate (%)")
plt.tight_layout()
plt.savefig(
    "charts/03_repayment_rate_by_credit_score.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()
# Finding:
# Compare repayment rates across credit score categories.
# Higher repayment rates among higher credit scores would
# suggest an association between credit score and repayment.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")

print("\nColumn names:")
print(df.columns.tolist())

print("\nLoan Status categories:")
print(df["Loan Status"].value_counts())

print("\nProfit examples:")
print(df["Profit"].head(10))

print("\nLoan Amount examples:")
print(df["Loan Amount"].head(10))
print("\nLoan Status categories:")
print(df["Loan Status"].value_counts())

print("\nProfit examples:")
print(df["Profit"].head(10))

print("\nLoan Amount examples:")
print(df["Loan Amount"].head(10))