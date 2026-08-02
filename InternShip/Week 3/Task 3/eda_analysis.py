from pathlib import Path
import py_compile

 

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Saves charts without opening many chart windows

import matplotlib.pyplot as plt
import seaborn as sns


# ==============================================
# 1. SETTINGS AND PROJECT PATHS
# ==============================================

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHARTS_DIR = BASE_DIR / "charts"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Change this only if your CSV has a different name.
DATA_FILE = DATA_DIR / "customer_data_cleaned.csv"


def check_project_folders():
    """Check that the manually created project folders exist."""
    required_folders = [DATA_DIR, CHARTS_DIR, OUTPUTS_DIR]

    missing_folders = [
        str(folder) for folder in required_folders if not folder.exists()
    ]

    if missing_folders:
        raise FileNotFoundError(
            "These folders are missing:\n- "
            + "\n- ".join(missing_folders)
            + "\nCreate them before running the script."
        )


def find_dataset():
    """
    Use customer_data_cleaned.csv when available.
    Otherwise, use the first CSV found in the data folder.
    """
    if DATA_FILE.exists():
        return DATA_FILE

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV dataset was found inside:\n{DATA_DIR}"
        )

    print(
        f"'{DATA_FILE.name}' was not found. "
        f"Using '{csv_files[0].name}' instead."
    )
    return csv_files[0]


def save_plot(filename):
    """Save the current Matplotlib figure and close it."""
    plt.tight_layout()
    plt.savefig(
        CHARTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def validate_columns(dataframe):
    """Check that all columns required by this EDA are available."""
    required_columns = [
        "ID",
        "Year_Birth",
        "Education",
        "Marital_Status",
        "Income",
        "Kidhome",
        "Teenhome",
        "Dt_Customer",
        "Recency",
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "NumWebVisitsMonth",
        "AcceptedCmp1",
        "AcceptedCmp2",
        "AcceptedCmp3",
        "AcceptedCmp4",
        "AcceptedCmp5",
        "Complain",
        "Response"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise KeyError(
            "The following required columns are missing:\n- "
            + "\n- ".join(missing_columns)
        )


# ==============================================
# 2. LOAD DATASET
# ==============================================

check_project_folders()
dataset_path = find_dataset()

# sep=None detects comma, tab, or semicolon delimiters automatically.
df = pd.read_csv(
    dataset_path,
    sep=None,
    engine="python"
)

# Remove accidental spaces from column names.
df.columns = df.columns.str.strip()

validate_columns(df)

print("=" * 65)
print("MODULE 4: EXPLORATORY DATA ANALYSIS")
print("=" * 65)
print(f"Dataset loaded: {dataset_path.name}")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")


# ==============================================
# 3. DATASET OVERVIEW
# ==============================================

print("\n1. DATASET OVERVIEW")
print("-" * 65)

print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

duplicate_count = int(df.duplicated().sum())
print(f"\nDuplicate records: {duplicate_count}")

missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": df.isnull().sum().values,
    "Missing_Percentage": (
        df.isnull().sum().values / len(df) * 100
    ).round(2)
})

missing_report.to_csv(
    OUTPUTS_DIR / "missing_values_report.csv",
    index=False
)

descriptive_statistics = df.describe(
    include="all"
).transpose()

descriptive_statistics.to_csv(
    OUTPUTS_DIR / "descriptive_statistics.csv"
)

dataset_summary = pd.DataFrame({
    "Metric": [
        "Dataset File",
        "Number of Rows",
        "Number of Columns",
        "Duplicate Records",
        "Total Missing Values"
    ],
    "Value": [
        dataset_path.name,
        df.shape[0],
        df.shape[1],
        duplicate_count,
        int(df.isnull().sum().sum())
    ]
})

dataset_summary.to_csv(
    OUTPUTS_DIR / "dataset_summary.csv",
    index=False
)

print("\nMissing-value report saved.")
print("Descriptive statistics saved.")
print("Dataset summary saved.")


# ==============================================
# 4. DATA TYPE PREPARATION
# ==============================================

numeric_columns = [
    "ID",
    "Year_Birth",
    "Income",
    "Kidhome",
    "Teenhome",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Complain",
    "Response"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

df["Education"] = df["Education"].fillna("Unknown").astype(str)
df["Marital_Status"] = (
    df["Marital_Status"].fillna("Unknown").astype(str)
)

df["Dt_Customer"] = pd.to_datetime(
    df["Dt_Customer"],
    errors="coerce",
    dayfirst=True
)


# ==============================================
# 5. FEATURE CREATION FOR EDA
# ==============================================

print("\n2. CREATING EDA FEATURES")
print("-" * 65)

valid_customer_years = df["Dt_Customer"].dt.year.dropna()

if valid_customer_years.empty:
    reference_year = 2014
else:
    reference_year = int(valid_customer_years.max())

df["Age"] = reference_year - df["Year_Birth"]

df["Total_Children"] = (
    df["Kidhome"].fillna(0) +
    df["Teenhome"].fillna(0)
)

product_columns = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

df["Total_Spending"] = (
    df[product_columns]
    .fillna(0)
    .sum(axis=1)
)

purchase_columns = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]

df["Total_Purchases"] = (
    df[purchase_columns]
    .fillna(0)
    .sum(axis=1)
)

campaign_columns = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response"
]

df["Total_Campaign_Acceptance"] = (
    df[campaign_columns]
    .fillna(0)
    .sum(axis=1)
)

df["Web_Conversion_Ratio"] = np.where(
    df["NumWebVisitsMonth"].fillna(0) > 0,
    df["NumWebPurchases"].fillna(0)
    / df["NumWebVisitsMonth"].replace(0, np.nan),
    0
)

df["Web_Conversion_Ratio"] = (
    df["Web_Conversion_Ratio"]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 30, 40, 50, 60, 70, 100],
    labels=[
        "Under 30",
        "30-39",
        "40-49",
        "50-59",
        "60-69",
        "70+"
    ],
    include_lowest=True
)

df["Website_Engagement"] = pd.cut(
    df["NumWebVisitsMonth"],
    bins=[-1, 2, 5, float("inf")],
    labels=["Low", "Medium", "High"]
)

df["Activity_Status"] = pd.cut(
    df["Recency"],
    bins=[-1, 30, 60, float("inf")],
    labels=["Active", "At Risk", "Inactive"]
)

df["Has_Children"] = np.where(
    df["Total_Children"] > 0,
    "With Children",
    "Without Children"
)

age_anomalies = df.loc[
    (df["Age"] < 18) | (df["Age"] > 100),
    ["ID", "Year_Birth", "Age"]
]

age_anomalies.to_csv(
    OUTPUTS_DIR / "age_anomalies.csv",
    index=False
)

print(f"Reference year used for Age: {reference_year}")
print(f"Age anomalies found: {len(age_anomalies)}")
print("EDA features created successfully.")


# ==============================================
# 6. CUSTOMER DEMOGRAPHIC ANALYSIS
# ==============================================

print("\n3. CUSTOMER DEMOGRAPHIC ANALYSIS")
print("-" * 65)

# Age histogram
plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="Age",
    bins=20,
    kde=True
)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
save_plot("age_distribution.png")

# Age box plot
plt.figure(figsize=(9, 4))
sns.boxplot(
    data=df,
    x="Age"
)
plt.title("Customer Age Box Plot")
plt.xlabel("Age")
save_plot("age_boxplot.png")

# Income histogram
plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="Income",
    bins=30,
    kde=True
)
plt.title("Customer Income Distribution")
plt.xlabel("Income")
plt.ylabel("Number of Customers")
save_plot("income_distribution.png")

# Income box plot
plt.figure(figsize=(9, 4))
sns.boxplot(
    data=df,
    x="Income"
)
plt.title("Customer Income Box Plot")
plt.xlabel("Income")
save_plot("income_boxplot.png")

# Education count plot
education_order = df["Education"].value_counts().index
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="Education",
    order=education_order
)
plt.title("Education Level Distribution")
plt.xlabel("Education")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)
save_plot("education_distribution.png")

# Marital-status count plot
marital_order = df["Marital_Status"].value_counts().index
plt.figure(figsize=(10, 5))
sns.countplot(
    data=df,
    x="Marital_Status",
    order=marital_order
)
plt.title("Marital Status Distribution")
plt.xlabel("Marital Status")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)
save_plot("marital_status_distribution.png")

# Marital-status pie chart
marital_counts = df["Marital_Status"].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(
    marital_counts.values,
    labels=marital_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Marital Status Percentage")
save_plot("marital_status_pie.png")

# Household composition
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Total_Children",
    order=sorted(df["Total_Children"].dropna().unique())
)
plt.title("Household Composition")
plt.xlabel("Total Children and Teenagers")
plt.ylabel("Number of Customers")
save_plot("household_composition.png")

# Children and teenagers comparison
children_summary = pd.DataFrame({
    "Household Member": ["Children", "Teenagers"],
    "Total": [
        df["Kidhome"].sum(),
        df["Teenhome"].sum()
    ]
})

plt.figure(figsize=(7, 5))
sns.barplot(
    data=children_summary,
    x="Household Member",
    y="Total"
)
plt.title("Children and Teenagers in Customer Households")
plt.xlabel("Household Member")
plt.ylabel("Total Count")
save_plot("children_teenagers_comparison.png")

print("Demographic charts saved.")


# ==============================================
# 7. CUSTOMER SPENDING ANALYSIS
# ==============================================

print("\n4. CUSTOMER SPENDING ANALYSIS")
print("-" * 65)

product_spending = pd.Series({
    "Wine": df["MntWines"].sum(),
    "Fruits": df["MntFruits"].sum(),
    "Meat": df["MntMeatProducts"].sum(),
    "Fish": df["MntFishProducts"].sum(),
    "Sweets": df["MntSweetProducts"].sum(),
    "Gold": df["MntGoldProds"].sum()
}).sort_values(ascending=False)

product_spending_report = product_spending.reset_index()
product_spending_report.columns = [
    "Product_Category",
    "Total_Spending"
]

product_spending_report.to_csv(
    OUTPUTS_DIR / "product_spending_summary.csv",
    index=False
)

# Product-category bar chart
plt.figure(figsize=(9, 5))
sns.barplot(
    data=product_spending_report,
    x="Product_Category",
    y="Total_Spending"
)
plt.title("Total Spending by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Spending")
save_plot("product_category_spending.png")

# Total-spending histogram
plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="Total_Spending",
    bins=30,
    kde=True
)
plt.title("Total Customer Spending Distribution")
plt.xlabel("Total Spending")
plt.ylabel("Number of Customers")
save_plot("total_spending_distribution.png")

# Total-spending box plot
plt.figure(figsize=(9, 4))
sns.boxplot(
    data=df,
    x="Total_Spending"
)
plt.title("Total Customer Spending Box Plot")
plt.xlabel("Total Spending")
save_plot("total_spending_boxplot.png")

# Average spending by education
education_spending = (
    df.groupby("Education", observed=False)["Total_Spending"]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)

education_spending.to_csv(
    OUTPUTS_DIR / "spending_by_education.csv",
    index=False
)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=education_spending,
    x="Education",
    y="Total_Spending"
)
plt.title("Average Spending by Education")
plt.xlabel("Education")
plt.ylabel("Average Total Spending")
plt.xticks(rotation=45)
save_plot("spending_by_education.png")

# Stacked product spending by education
stacked_spending = (
    df.groupby("Education", observed=False)[product_columns]
    .mean()
)

stacked_spending.columns = [
    "Wine",
    "Fruits",
    "Meat",
    "Fish",
    "Sweets",
    "Gold"
]

stacked_spending.plot(
    kind="bar",
    stacked=True,
    figsize=(11, 6)
)
plt.title("Average Product Spending by Education")
plt.xlabel("Education")
plt.ylabel("Average Spending")
plt.xticks(rotation=45)
save_plot("stacked_spending_by_education.png")

# Spending with and without children
children_spending = (
    df.groupby("Has_Children")["Total_Spending"]
    .agg(["count", "mean", "median", "sum"])
    .round(2)
)

children_spending.to_csv(
    OUTPUTS_DIR / "spending_by_children.csv"
)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="Has_Children",
    y="Total_Spending",
    estimator=np.mean,
    errorbar=None
)
plt.title("Average Spending: With and Without Children")
plt.xlabel("Household Type")
plt.ylabel("Average Total Spending")
save_plot("spending_by_children.png")

print("Spending charts and summaries saved.")


# ==============================================
# 8. PURCHASING BEHAVIOUR ANALYSIS
# ==============================================

print("\n5. PURCHASING BEHAVIOUR ANALYSIS")
print("-" * 65)

purchase_channels = pd.Series({
    "Web": df["NumWebPurchases"].sum(),
    "Catalog": df["NumCatalogPurchases"].sum(),
    "Store": df["NumStorePurchases"].sum()
}).sort_values(ascending=False)

purchase_channel_report = purchase_channels.reset_index()
purchase_channel_report.columns = [
    "Purchase_Channel",
    "Total_Purchases"
]

purchase_channel_report.to_csv(
    OUTPUTS_DIR / "purchase_channel_summary.csv",
    index=False
)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=purchase_channel_report,
    x="Purchase_Channel",
    y="Total_Purchases"
)
plt.title("Purchases by Channel")
plt.xlabel("Purchase Channel")
plt.ylabel("Total Purchases")
save_plot("purchases_by_channel.png")

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="Total_Purchases",
    bins=25,
    kde=True
)
plt.title("Total Purchases Distribution")
plt.xlabel("Total Purchases")
plt.ylabel("Number of Customers")
save_plot("total_purchases_distribution.png")

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df,
    x="Income",
    y="Total_Purchases",
    alpha=0.6
)
plt.title("Income vs Total Purchases")
plt.xlabel("Income")
plt.ylabel("Total Purchases")
save_plot("income_vs_purchases.png")

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="NumDealsPurchases",
    discrete=True
)
plt.title("Deal Purchases Distribution")
plt.xlabel("Number of Deal Purchases")
plt.ylabel("Number of Customers")
save_plot("deal_purchases_distribution.png")

print("Purchasing-behaviour charts saved.")


# ==============================================
# 9. WEBSITE ENGAGEMENT ANALYSIS
# ==============================================

print("\n6. WEBSITE ENGAGEMENT ANALYSIS")
print("-" * 65)

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="NumWebVisitsMonth",
    bins=15,
    kde=True
)
plt.title("Monthly Website Visits")
plt.xlabel("Website Visits per Month")
plt.ylabel("Number of Customers")
save_plot("website_visits.png")

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df,
    x="NumWebVisitsMonth",
    y="NumWebPurchases",
    hue="Website_Engagement",
    alpha=0.7
)
plt.title("Website Visits vs Web Purchases")
plt.xlabel("Monthly Website Visits")
plt.ylabel("Web Purchases")
save_plot("visits_vs_web_purchases.png")

plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Website_Engagement",
    order=["Low", "Medium", "High"]
)
plt.title("Website Engagement Categories")
plt.xlabel("Engagement Level")
plt.ylabel("Number of Customers")
save_plot("website_engagement_categories.png")

if df["NumWebVisitsMonth"].dropna().nunique() > 1:
    plt.figure(figsize=(9, 5))
    sns.kdeplot(
        data=df,
        x="NumWebVisitsMonth",
        fill=True
    )
    plt.title("Website Visits Density Plot")
    plt.xlabel("Website Visits per Month")
    plt.ylabel("Density")
    save_plot("website_visits_density.png")

high_visit_low_purchase = df[
    (df["NumWebVisitsMonth"] >= 6)
    & (df["NumWebPurchases"] <= 2)
].copy()

high_visit_low_purchase.to_csv(
    OUTPUTS_DIR / "high_visit_low_purchase_customers.csv",
    index=False
)

print(
    "High-visit, low-purchase customers:",
    len(high_visit_low_purchase)
)
print("Website-engagement charts saved.")


# ==============================================
# 10. CUSTOMER RECENCY ANALYSIS
# ==============================================

print("\n7. CUSTOMER RECENCY ANALYSIS")
print("-" * 65)

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="Recency",
    bins=20,
    kde=True
)
plt.title("Customer Recency Distribution")
plt.xlabel("Days Since Last Purchase")
plt.ylabel("Number of Customers")
save_plot("recency_distribution.png")

plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Activity_Status",
    order=["Active", "At Risk", "Inactive"]
)
plt.title("Customer Activity Status")
plt.xlabel("Activity Status")
plt.ylabel("Number of Customers")
save_plot("activity_status.png")

activity_summary = (
    df["Activity_Status"]
    .value_counts(dropna=False)
    .rename_axis("Activity_Status")
    .reset_index(name="Customer_Count")
)

activity_summary.to_csv(
    OUTPUTS_DIR / "activity_status_summary.csv",
    index=False
)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="Activity_Status",
    y="Total_Spending",
    order=["Active", "At Risk", "Inactive"],
    estimator=np.mean,
    errorbar=None
)
plt.title("Average Spending by Activity Status")
plt.xlabel("Activity Status")
plt.ylabel("Average Total Spending")
save_plot("spending_by_activity_status.png")

print("Recency-analysis charts saved.")


# ==============================================
# 11. MARKETING CAMPAIGN ANALYSIS
# ==============================================

print("\n8. MARKETING CAMPAIGN ANALYSIS")
print("-" * 65)

campaign_rates = (
    df[campaign_columns]
    .mean()
    .mul(100)
    .round(2)
)

campaign_report = pd.DataFrame({
    "Campaign": campaign_rates.index,
    "Acceptance_Rate_Percent": campaign_rates.values
}).sort_values(
    by="Acceptance_Rate_Percent",
    ascending=False
)

campaign_report.to_csv(
    OUTPUTS_DIR / "campaign_performance.csv",
    index=False
)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=campaign_report,
    x="Campaign",
    y="Acceptance_Rate_Percent"
)
plt.title("Campaign Acceptance Rates")
plt.xlabel("Campaign")
plt.ylabel("Acceptance Rate (%)")
plt.xticks(rotation=45)
save_plot("campaign_acceptance_rates.png")

response_counts = (
    df["Response"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

plt.figure(figsize=(7, 7))
plt.pie(
    response_counts.values,
    labels=["Rejected", "Accepted"],
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Latest Campaign Response")
save_plot("latest_campaign_response.png")

responders = df[
    df["Total_Campaign_Acceptance"] > 0
].copy()

responder_profile = responders[
    [
        "Income",
        "Age",
        "Total_Spending",
        "Total_Purchases",
        "Recency",
        "Total_Children"
    ]
].mean().round(2)

responder_profile.rename(
    "Average_Value"
).to_csv(
    OUTPUTS_DIR / "campaign_responder_profile.csv"
)

print("Campaign charts and reports saved.")


# ==============================================
# 12. CUSTOMER COMPLAINT ANALYSIS
# ==============================================

print("\n9. CUSTOMER COMPLAINT ANALYSIS")
print("-" * 65)

complaint_count = int(df["Complain"].fillna(0).sum())
complaint_percentage = round(
    df["Complain"].fillna(0).mean() * 100,
    2
)

complaint_summary = pd.DataFrame({
    "Metric": [
        "Complaint Count",
        "Complaint Percentage"
    ],
    "Value": [
        complaint_count,
        complaint_percentage
    ]
})

complaint_summary.to_csv(
    OUTPUTS_DIR / "complaint_summary.csv",
    index=False
)

plt.figure(figsize=(7, 5))
sns.countplot(
    data=df,
    x="Complain",
    order=[0, 1]
)
plt.title("Customer Complaint Frequency")
plt.xlabel("Complaint Status")
plt.ylabel("Number of Customers")
plt.xticks([0, 1], ["No Complaint", "Complaint"])
save_plot("complaint_frequency.png")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Complain",
    y="Total_Spending",
    order=[0, 1]
)
plt.title("Complaints vs Total Spending")
plt.xlabel("Complaint Status")
plt.ylabel("Total Spending")
plt.xticks([0, 1], ["No Complaint", "Complaint"])
save_plot("complaints_vs_spending.png")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Complain",
    y="Income",
    order=[0, 1]
)
plt.title("Complaints vs Income")
plt.xlabel("Complaint Status")
plt.ylabel("Income")
plt.xticks([0, 1], ["No Complaint", "Complaint"])
save_plot("complaints_vs_income.png")

complaint_correlation_columns = [
    "Complain",
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency"
]

complaint_correlation = df[
    complaint_correlation_columns
].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(
    complaint_correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)
plt.title("Complaint Correlation Heatmap")
save_plot("complaint_correlation_heatmap.png")

print("Complaint charts and report saved.")


# ==============================================
# 13. CORRELATION ANALYSIS
# ==============================================

print("\n10. CORRELATION ANALYSIS")
print("-" * 65)

correlation_columns = [
    "Income",
    "Age",
    "Total_Children",
    "Recency",
    "Total_Spending",
    "Total_Purchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "NumDealsPurchases",
    "Total_Campaign_Acceptance",
    "Complain"
]

correlation_matrix = df[
    correlation_columns
].corr(method="pearson")

correlation_matrix.to_csv(
    OUTPUTS_DIR / "correlation_matrix.csv"
)

plt.figure(figsize=(14, 10))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)
plt.title("Correlation Matrix")
save_plot("correlation_heatmap.png")

target_correlations = (
    correlation_matrix["Total_Spending"]
    .drop("Total_Spending")
    .sort_values(ascending=False)
)

target_correlations.rename(
    "Correlation_With_Total_Spending"
).to_csv(
    OUTPUTS_DIR / "strongest_correlations.csv"
)

correlation_plot_data = (
    target_correlations
    .reset_index()
)

correlation_plot_data.columns = [
    "Variable",
    "Correlation"
]

plt.figure(figsize=(10, 6))
sns.barplot(
    data=correlation_plot_data,
    y="Variable",
    x="Correlation"
)
plt.title("Correlations with Total Spending")
plt.xlabel("Pearson Correlation")
plt.ylabel("Variable")
save_plot("correlations_with_total_spending.png")

print("Correlation matrix and charts saved.")


# ==============================================
# 14. CUSTOMER SEGMENTATION
# ==============================================

print("\n11. CUSTOMER SEGMENTATION")
print("-" * 65)

high_spending_threshold = df[
    "Total_Spending"
].quantile(0.75)

low_spending_threshold = df[
    "Total_Spending"
].quantile(0.25)

frequent_purchase_threshold = df[
    "Total_Purchases"
].quantile(0.75)

high_deal_threshold = df[
    "NumDealsPurchases"
].quantile(0.75)

conditions = [
    (
        (df["Total_Spending"] >= high_spending_threshold)
        & (
            df["Total_Purchases"]
            >= frequent_purchase_threshold
        )
        & (df["Recency"] <= 30)
    ),
    df["Total_Spending"] >= high_spending_threshold,
    df["Total_Purchases"] >= frequent_purchase_threshold,
    df["NumDealsPurchases"] >= high_deal_threshold,
    df["Total_Campaign_Acceptance"] >= 1,
    df["Recency"] > 60,
    df["Total_Spending"] <= low_spending_threshold
]

segment_names = [
    "Loyal High-Value",
    "High-Value",
    "Frequent Buyer",
    "Discount Seeker",
    "Campaign Responder",
    "Inactive",
    "Low-Value"
]

df["Customer_Segment"] = np.select(
    conditions,
    segment_names,
    default="Regular Customer"
)

segment_order = (
    df["Customer_Segment"]
    .value_counts()
    .index
)

plt.figure(figsize=(11, 6))
sns.countplot(
    data=df,
    y="Customer_Segment",
    order=segment_order
)
plt.title("Customer Segmentation")
plt.xlabel("Number of Customers")
plt.ylabel("Customer Segment")
save_plot("customer_segments.png")

segment_summary = (
    df.groupby("Customer_Segment")
    .agg(
        Customers=("ID", "count"),
        Average_Income=("Income", "mean"),
        Average_Age=("Age", "mean"),
        Average_Spending=("Total_Spending", "mean"),
        Average_Purchases=("Total_Purchases", "mean"),
        Average_Recency=("Recency", "mean"),
        Average_Campaign_Acceptance=(
            "Total_Campaign_Acceptance",
            "mean"
        )
    )
    .round(2)
    .sort_values(
        by="Average_Spending",
        ascending=False
    )
)

segment_summary.to_csv(
    OUTPUTS_DIR / "segment_summary.csv"
)

segment_spending = (
    segment_summary["Average_Spending"]
    .sort_values(ascending=False)
    .reset_index()
)

plt.figure(figsize=(11, 6))
sns.barplot(
    data=segment_spending,
    y="Customer_Segment",
    x="Average_Spending"
)
plt.title("Average Spending by Customer Segment")
plt.xlabel("Average Total Spending")
plt.ylabel("Customer Segment")
save_plot("average_spending_by_segment.png")

df.to_csv(
    OUTPUTS_DIR / "customer_segmented_data.csv",
    index=False
)

print("Customer segments and segment summary saved.")


# ==============================================
# 15. BUSINESS INSIGHTS
# ==============================================

print("\n12. BUSINESS INSIGHTS")
print("-" * 65)

top_spending_customers = df[
    [
        "ID",
        "Income",
        "Age",
        "Education",
        "Marital_Status",
        "Total_Children",
        "Total_Spending",
        "Total_Purchases",
        "Recency",
        "Customer_Segment"
    ]
].sort_values(
    by="Total_Spending",
    ascending=False
).head(10)

top_spending_customers.to_csv(
    OUTPUTS_DIR / "top_spending_customers.csv",
    index=False
)

highest_revenue_product = product_spending.idxmax()
highest_revenue_amount = float(product_spending.max())

income_spending_correlation = round(
    df[["Income", "Total_Spending"]]
    .corr()
    .iloc[0, 1],
    3
)

most_popular_channel = purchase_channels.idxmax()
most_popular_channel_purchases = int(
    purchase_channels.max()
)

best_campaign = campaign_report.iloc[0]["Campaign"]
best_campaign_rate = float(
    campaign_report.iloc[0][
        "Acceptance_Rate_Percent"
    ]
)

worst_campaign = campaign_report.iloc[-1]["Campaign"]
worst_campaign_rate = float(
    campaign_report.iloc[-1][
        "Acceptance_Rate_Percent"
    ]
)

inactive_count = int(
    (df["Activity_Status"] == "Inactive").sum()
)

inactive_percentage = round(
    inactive_count / len(df) * 100,
    2
)

highest_web_visits = float(
    df["NumWebVisitsMonth"].max()
)

most_common_segment = (
    df["Customer_Segment"]
    .value_counts()
    .idxmax()
)

average_age = round(df["Age"].mean(), 2)
average_income = round(df["Income"].mean(), 2)
average_spending = round(
    df["Total_Spending"].mean(),
    2
)

children_mean_spending = round(
    df.loc[
        df["Has_Children"] == "With Children",
        "Total_Spending"
    ].mean(),
    2
)

no_children_mean_spending = round(
    df.loc[
        df["Has_Children"] == "Without Children",
        "Total_Spending"
    ].mean(),
    2
)

strongest_positive_variable = (
    target_correlations.idxmax()
)

strongest_positive_value = round(
    target_correlations.max(),
    3
)

strongest_negative_variable = (
    target_correlations.idxmin()
)

strongest_negative_value = round(
    target_correlations.min(),
    3
)

business_summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Average Age",
        "Average Income",
        "Average Total Spending",
        "Highest Revenue Product",
        "Highest Product Revenue",
        "Most Popular Purchase Channel",
        "Purchases in Most Popular Channel",
        "Best Campaign",
        "Best Campaign Acceptance Rate (%)",
        "Weakest Campaign",
        "Weakest Campaign Acceptance Rate (%)",
        "Inactive Customers",
        "Inactive Customer Percentage (%)",
        "High-Visit Low-Purchase Customers",
        "Complaint Count",
        "Complaint Percentage (%)",
        "Most Common Customer Segment",
        "Income-Spending Correlation",
        "Strongest Positive Spending Correlation",
        "Strongest Positive Correlation Value",
        "Strongest Negative Spending Correlation",
        "Strongest Negative Correlation Value"
    ],
    "Value": [
        len(df),
        average_age,
        average_income,
        average_spending,
        highest_revenue_product,
        highest_revenue_amount,
        most_popular_channel,
        most_popular_channel_purchases,
        best_campaign,
        best_campaign_rate,
        worst_campaign,
        worst_campaign_rate,
        inactive_count,
        inactive_percentage,
        len(high_visit_low_purchase),
        complaint_count,
        complaint_percentage,
        most_common_segment,
        income_spending_correlation,
        strongest_positive_variable,
        strongest_positive_value,
        strongest_negative_variable,
        strongest_negative_value
    ]
})

business_summary.to_csv(
    OUTPUTS_DIR / "business_summary.csv",
    index=False
)

insights_text = f"""
MODULE 4: CUSTOMER MARKETING EDA - BUSINESS INSIGHTS

1. Dataset Overview
The analysis contains {len(df)} customers and {df.shape[1]} final columns.

2. Customer Profile
The average customer age is {average_age} years.
The average customer income is {average_income:,.2f}.

3. Spending
The average total customer spending is {average_spending:,.2f}.
{highest_revenue_product} generates the highest product revenue at
{highest_revenue_amount:,.2f}.

4. Income and Spending
The Pearson correlation between income and total spending is
{income_spending_correlation}.

5. Purchase Channel
The most popular purchase channel is {most_popular_channel}, with
{most_popular_channel_purchases} total purchases.

6. Campaign Performance
The best campaign is {best_campaign}, with an acceptance rate of
{best_campaign_rate:.2f}%.
The weakest campaign is {worst_campaign}, with an acceptance rate of
{worst_campaign_rate:.2f}%.

7. Customer Activity
There are {inactive_count} inactive customers, representing
{inactive_percentage:.2f}% of the dataset.

8. Website Engagement
There are {len(high_visit_low_purchase)} customers who visit the website
frequently but make few web purchases.
The maximum recorded monthly website visits is {highest_web_visits:.0f}.

9. Customers With and Without Children
Customers with children spend an average of {children_mean_spending:,.2f}.
Customers without children spend an average of
{no_children_mean_spending:,.2f}.

10. Customer Segmentation
The largest customer segment is {most_common_segment}.

11. Correlation Findings
The strongest positive correlation with total spending is
{strongest_positive_variable} ({strongest_positive_value}).
The strongest negative correlation with total spending is
{strongest_negative_variable} ({strongest_negative_value}).

12. Recommendations
- Reward high-value and loyal customers with exclusive benefits.
- Re-engage inactive customers with personalized offers.
- Target frequent website visitors who make few purchases.
- Focus future campaigns on the characteristics of successful responders.
- Promote the highest-revenue product to suitable customer segments.
- Use income, spending, purchase frequency, and recency for targeting.
- Create separate offers for households with and without children.
- Monitor and follow up on customer complaints.
""".strip()

with open(
    OUTPUTS_DIR / "business_insights.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(insights_text)

print(insights_text)


# ==============================================
# 16. FINAL COMPLETION MESSAGE
# ==============================================

print("\n" + "=" * 65)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 65)
print(f"Charts saved in: {CHARTS_DIR}")
print(f"Reports saved in: {OUTPUTS_DIR}")
print(
    f"Total chart files created: "
    f"{len(list(CHARTS_DIR.glob('*.png')))}"
)
print(
    f"Total output files created: "
    f"{len(list(OUTPUTS_DIR.iterdir()))}"
)


 

 