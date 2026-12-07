"""
ISM2411 Capstone Practice — Marketing Campaign Results Analysis
Author: sabie
Date:   2026-12-06

Business Questions:
  1. Which channels return more than they cost (revenue / spend)?
  2. Which campaign type turns clicks into purchases best?
  3. How much do November and December change spending and results?
  4. How do regions compare in total revenue, spend, and negative-revenue days?
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_marketing.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names to lowercase snake_case
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

# Remove exact duplicate rows
# Reason: duplicate campaign records would double-count spend, clicks, and revenue
df = df.drop_duplicates()

# Parse dates with mixed formats and drop rows missing valid dates
# Reason: time-series and seasonal month analysis require valid dates
df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
df = df.dropna(subset=["date"])

# Clean currency text ("$1,299.00", "-$45.00") into numeric floats
for col in ["spend", "revenue"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert count columns to numeric
for col in ["impressions", "clicks", "conversions"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Standardize category text casing/whitespace and map known misspellings
df["channel"] = df["channel"].astype(str).str.strip().str.title()
df["channel"] = df["channel"].replace({
    "Paid Serch": "Paid Search",
    "Socail Media": "Social Media",
})
df["campaign_type"] = df["campaign_type"].astype(str).str.strip().str.title()
df["region"] = df["region"].fillna("Unknown").astype(str).str.strip().str.title()

# Replace impossible placeholder conversions (9999) and impute missing conversions with median
# Reason: 9999 is an outlier placeholder; keeping negative revenue preserves refund-heavy days
df.loc[df["conversions"] == 9999, "conversions"] = np.nan
df["conversions"] = df["conversions"].fillna(df["conversions"].median())

print("Clean shape:", df.shape)
print(df.isnull().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter
df["roas"] = df["revenue"] / df["spend"].replace(0, np.nan)
df["cvr_pct"] = (df["conversions"] / df["clicks"].replace(0, np.nan)) * 100

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: Which channels return more than they cost (revenue / spend)?
q1 = df.groupby("channel", as_index=False).agg(
    spend=("spend", "sum"),
    revenue=("revenue", "sum"),
    neg_rev_rows=("revenue", lambda s: (s < 0).sum()),
)
q1["roas"] = q1["revenue"] / q1["spend"]
q1 = q1.sort_values("roas", ascending=False)
print("\nQ1 Channel ROAS:")
print(q1)

plt.figure(figsize=(9, 5))
sns.barplot(data=q1, x="channel", y="roas")
plt.axhline(1.0, linestyle="--", linewidth=1, color="black", label="Break-even (1.0x)")
plt.title("Return on Ad Spend (ROAS) by Channel")
plt.xlabel("Channel")
plt.ylabel("ROAS (Revenue / Spend)")
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()
plt.savefig("charts/q1_channel_roas.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Email (10.03x), Paid Search (4.13x), and Social Media (1.95x) exceed 1.0x ROAS, while Television (0.54x), Influencer (0.60x), and Display (0.97x) fall below break-even.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: Which campaign type turns clicks into purchases best?
q2 = df.groupby("campaign_type", as_index=False).agg(
    clicks=("clicks", "sum"),
    conversions=("conversions", "sum"),
)
q2["cvr_pct"] = (q2["conversions"] / q2["clicks"]) * 100
q2 = q2.sort_values("cvr_pct", ascending=False)
print("\nQ2 Campaign Conversion Rate:")
print(q2)

plt.figure(figsize=(8, 5))
sns.barplot(data=q2, x="campaign_type", y="cvr_pct")
plt.title("Click-to-Conversion Rate by Campaign Type")
plt.xlabel("Campaign Type")
plt.ylabel("Conversion Rate (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/q2_campaign_cvr.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Retargeting converts clicks at 5.84% (119,919 conversions on 2,054,079 clicks), outperforming Promotion (4.18%), Product Launch (3.01%), and Awareness (1.53%).

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: How much do November and December change spending and results?
q3 = df.groupby("month", as_index=False).agg(
    spend=("spend", "sum"),
    revenue=("revenue", "sum"),
    conversions=("conversions", "sum"),
)
print("\nQ3 Monthly Summary:")
print(q3)

plt.figure(figsize=(9, 5))
plt.plot(q3["month"], q3["spend"], marker="o", label="Spend ($)")
plt.plot(q3["month"], q3["revenue"], marker="s", label="Revenue ($)")
plt.title("Monthly Ad Spend vs. Revenue")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.ylabel("Dollars ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_monthly_spend_revenue.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: November and December average $3,488,920.96 in monthly spend and $5,078,632.78 in monthly revenue, compared with $1,634,076.67 spend and $2,310,522.10 revenue in January–October.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Question 4: How do regions compare in total revenue, spend, and negative-revenue days?
q4 = (
    df.groupby("region", as_index=False)
    .agg(
        rows=("revenue", "count"),
        spend=("spend", "sum"),
        revenue=("revenue", "sum"),
        neg_rev_rows=("revenue", lambda s: (s < 0).sum()),
        neg_rev_amount=("revenue", lambda s: s[s < 0].sum()),
    )
)
q4["roas"] = q4["revenue"] / q4["spend"]
q4["rev_share_pct"] = (q4["revenue"] / df["revenue"].sum()) * 100
q4["neg_rev_rate_pct"] = (q4["neg_rev_rows"] / q4["rows"]) * 100
q4 = q4.sort_values("revenue", ascending=False)
print("\nQ4 Regional Summary:")
print(q4)

plt.figure(figsize=(9, 5))
sns.barplot(data=q4, x="region", y="revenue")
plt.title("Total Marketing Revenue by Region")
plt.xlabel("Region")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/q4_region_revenue.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Southeast leads total revenue at $8,443,008.19 (25.38% share, 1.32x ROAS), while Southwest (1.51x) and Northeast (1.50x) post the highest ROAS and West (3.06%) has the highest negative-revenue rate among named regions.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")