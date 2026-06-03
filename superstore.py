import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("superstore.csv")

# Convert Order Date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Set plotting style
sns.set_style("whitegrid")

# 1. Dataset Overview
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nSummary Statistics:")
print(df.describe())

# 2. Sales by Category
plt.figure(figsize=(8, 5))
category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
sns.barplot(
    x=category_sales.index,
    y=category_sales.values
)
plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("sales_by_category.png")
plt.show()

# 3. Monthly Sales Trend
monthly_sales = (
    df.groupby(df["Order Date"].dt.to_period("M"))["Sales"]
    .sum()
    .reset_index()
)
monthly_sales["Order Date"] = monthly_sales["Order Date"].astype(str)
plt.figure(figsize=(12, 5))
sns.lineplot(
    data=monthly_sales,
    x="Order Date",
    y="Sales",
    marker="o"
)
plt.xticks(rotation=45)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("monthly_sales_trend.png")
plt.show()

# 4. Sales vs Profit
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Sales",
    y="Profit",
    alpha=0.6
)
plt.title("Sales vs Profit")
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.tight_layout()
plt.savefig("sales_vs_profit.png")
plt.show()

# 5. Correlation Heatmap
numeric_cols = df.select_dtypes(include=["number"])
plt.figure(figsize=(8, 6))
sns.heatmap(
    numeric_cols.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()
print("\nEDA Completed Successfully!")