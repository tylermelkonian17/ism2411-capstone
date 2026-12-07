"""
ISM2411 Capstone — [Retail] Analysis
Author: [Tyler Melkonian]
Date:   [December 6, 2026]

Business Questions:
  1. Which category drives the most revenue, and is it the same in every region?
  2. Which categories get returned most, and what do returns cost?
  3. Do Corporate customers place bigger orders than Consumers?

AI Disclosure: [What, if anything, you used AI for]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "capstone/data/capstone_retail.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without an order date
df = df.dropna(subset=["order_date"])

# Parse order_date — coerce bad dates to NaT
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# Fix unit_price: strip "$" and ",", convert to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)

# Clean unit_price
df["unit_price"] = (
    df["unit_price"]
    .astype("string")
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.replace("(", "-", regex=False)
    .str.replace(")", "", regex=False)
    .str.strip()
)

# CHECK HOW RETURNS ARE STORED

print("\nUNIT PRICE VALUES:")
print(df["unit_price"].describe())

print("\nNEGATIVE UNIT PRICE COUNT:")
print((df["unit_price"] < 0).sum())

print("\nQUANTITY VALUES:")
print(df["quantity_sold"].describe())

print("\nNEGATIVE QUANTITY COUNT:")
print((df["quantity_sold"] < 0).sum())

print("\nSAMPLE NEGATIVE OR UNUSUAL ROWS:")
print(
    df[
        (df["unit_price"] < 0) |
        (df["quantity_sold"] < 0)
    ].head(10)
)

df["unit_price"] = pd.to_numeric(
    df["unit_price"],
    errors="coerce"
)


# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
df = df[df["unit_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["quantity_sold"] != 9999]

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Clean quantity_sold
df["quantity_sold"] = pd.to_numeric(
    df["quantity_sold"],
    errors="coerce"
)

# Fill missing quantities with the median
df["quantity_sold"] = df["quantity_sold"].fillna(
    df["quantity_sold"].median()
)

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Remove duplicates
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which category drives the most revenue, and is it the same in every region?
# ANALYSIS 1: REVENUE BY CATEGORY AND REGION
# ==========================================

sales = df[df["unit_price"] >= 0].copy()

sales["revenue"] = (
    sales["unit_price"] * sales["quantity_sold"]
)

# Total revenue by category
category_revenue = sales.groupby(
    "product_category"
)["revenue"].sum().sort_values(ascending=False)

print("\nANALYSIS 1: REVENUE BY CATEGORY")
print(category_revenue.round(2))

# Total revenue by category and region
region_category_revenue = sales.pivot_table(
    index="region",
    columns="product_category",
    values="revenue",
    aggfunc="sum",
    fill_value=0
)

print("\nREVENUE BY CATEGORY AND REGION:")
print(region_category_revenue.round(2))

# Highest revenue category in each region
print("\nTOP CATEGORY IN EACH REGION:")
print(region_category_revenue.idxmax(axis=1))

# CHART 1: REVENUE BY CATEGORY AND REGION
# ==========================================

# Separate sales from returns
sales = df[df["unit_price"] >= 0].copy()

# Calculate revenue
sales["revenue"] = sales["unit_price"] * sales["quantity_sold"]

# Group revenue by region and category
category_region = sales.groupby(
    ["region", "product_category"]
)["revenue"].sum().reset_index()

# Create grouped bar chart
plt.figure(figsize=(12, 6))

sns.barplot(
    data=category_region,
    x="region",
    y="revenue",
    hue="product_category"
)

plt.title("Revenue by Product Category and Region")
plt.xlabel("Region")
plt.ylabel("Total Revenue ($)")
plt.legend(title="Product Category")
plt.tight_layout()

plt.savefig("capstone/charts/q1_revenue_by_category_region.png")
plt.close()
# [Write a one-sentence finding in a comment]

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which categories get returned most, and what do returns cost?
# ANALYSIS 2: RETURNS BY CATEGORY
# ==========================================

returns = df[df["unit_price"] < 0].copy()

returns["return_cost"] = (
    returns["unit_price"].abs() * returns["quantity_sold"]
)

return_analysis = returns.groupby(
    "product_category"
).agg(
    number_of_returns=("unit_price", "count"),
    total_return_cost=("return_cost", "sum")
).sort_values(
    by="number_of_returns",
    ascending=False
)

print("\nANALYSIS 2: RETURNS BY CATEGORY")
print(return_analysis.round(2))

# Category with the most returns
print("\nCATEGORY WITH MOST RETURNS:")
print(return_analysis["number_of_returns"].idxmax())

# Total return cost across all categories
print("\nTOTAL RETURN COST:")
print(round(returns["return_cost"].sum(), 2))

# CHART 2: RETURNS BY PRODUCT CATEGORY
# ==========================================

# Identify returned items using negative unit prices
returns = df[df["unit_price"] < 0].copy()

# Calculate return value
returns["return_cost"] = (
    returns["unit_price"].abs() * returns["quantity_sold"]
)

# Group return count and cost by category
return_summary = returns.groupby(
    "product_category"
).agg(
    return_count=("unit_price", "count"),
    total_return_cost=("return_cost", "sum")
).reset_index()

# Create two side-by-side charts
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.barplot(
    data=return_summary,
    x="product_category",
    y="return_count",
    ax=axes[0]
)

axes[0].set_title("Number of Returns by Category")
axes[0].set_xlabel("Product Category")
axes[0].set_ylabel("Number of Returns")
axes[0].tick_params(axis="x", rotation=30)

sns.barplot(
    data=return_summary,
    x="product_category",
    y="total_return_cost",
    ax=axes[1]
)

axes[1].set_title("Return Cost by Category")
axes[1].set_xlabel("Product Category")
axes[1].set_ylabel("Return Cost ($)")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("capstone/charts/q2_returns_by_category.png")
plt.show()

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do Corporate customers place bigger orders than Consumers?
# ANALYSIS 3: CUSTOMER ORDER SIZE
# ==========================================

sales = df[df["unit_price"] >= 0].copy()

sales["order_value"] = (
    sales["unit_price"] * sales["quantity_sold"]
)

# Average order-line value by customer segment
segment_analysis = sales.groupby(
    "customer_segment"
).agg(
    average_order_value=("order_value", "mean"),
    number_of_sales=("order_value", "count")
)

print("\nANALYSIS 3: CUSTOMER SEGMENTS")
print(segment_analysis.round(2))

# Compare Corporate and Consumer
corporate_avg = segment_analysis.loc[
    "Corporate", "average_order_value"
]

consumer_avg = segment_analysis.loc[
    "Consumer", "average_order_value"
]

percentage_difference = (
    (corporate_avg - consumer_avg) / consumer_avg
) * 100

print("\nCORPORATE VS CONSUMER")
print("Corporate average:", round(corporate_avg, 2))
print("Consumer average:", round(consumer_avg, 2))
print("Percentage difference:", round(percentage_difference, 2), "%")

# CHART 3: CUSTOMER SEGMENT ORDER SIZE
# ==========================================

# Use sales only, excluding returned items
sales = df[df["unit_price"] >= 0].copy()

# Calculate order-line value
sales["order_value"] = (
    sales["unit_price"] * sales["quantity_sold"]
)

# Calculate average order-line value by segment
segment_summary = sales.groupby(
    "customer_segment"
)["order_value"].mean().reset_index()

# Create bar chart
plt.figure(figsize=(8, 5))

sns.barplot(
    data=segment_summary,
    x="customer_segment",
    y="order_value"
)

plt.title("Average Order Value by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Order-Line Value ($)")
plt.tight_layout()

plt.savefig("capstone/charts/q3_order_value_by_segment.png")
plt.show()

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("capstone/data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to capstone/data/clean_data.csv")