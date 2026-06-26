# =============================================================================
# Project : 1- ecommerce-customer-segmentation-analytics
# File    : 01_data_preparation.py
# Purpose : Prepare customer-level segmentation datasets from raw ecommerce data
# Author  : Abdoulaye Diop
# =============================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: PROJECT CONFIGURATION
# =============================================================================
# Purpose:
# Configure project directories, input/output file paths, and global settings.
#
# Objective:
# Ensure all scripts use a consistent folder structure and relative paths,
# making the project fully reproducible across different environments.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMER_FILE = RAW_DATA_DIR / "customer_master.csv"
SALES_FILE = RAW_DATA_DIR / "sales_transactions.csv"
BROWSING_FILE = RAW_DATA_DIR / "browsing_history.csv"
CAMPAIGN_FILE = RAW_DATA_DIR / "marketing_campaigns.csv"
PRODUCT_FILE = RAW_DATA_DIR / "product_master.csv"
REVIEW_FILE = RAW_DATA_DIR / "product_reviews.csv"

MODELING_DATASET_FILE = PROCESSED_DATA_DIR / "customer_segmentation_modeling_dataset.csv"
SCALED_FEATURES_FILE = PROCESSED_DATA_DIR / "customer_segmentation_scaled_features.csv"
DATA_DICTIONARY_FILE = PROCESSED_DATA_DIR / "customer_segmentation_data_dictionary.csv"
SUMMARY_FILE = PROCESSED_DATA_DIR / "data_preparation_summary.csv"
FEATURE_SUMMARY_FILE = PROCESSED_DATA_DIR / "customer_segmentation_feature_summary.csv"


# =============================================================================
# SECTION 2: HELPER FUNCTIONS
# =============================================================================
# Purpose:
# Define reusable utility functions used throughout the data preparation process.
#
# Objective:
# Reduce duplicated code while standardizing logging, validation,
# calculations, formatting, and error handling.
# =============================================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_metric(label: str, value) -> None:
    print(f"{label:<45}: {value}")


def validate_file(file_path: Path) -> None:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing required file: {file_path}")


def safe_divide(numerator, denominator):
    return np.where(denominator == 0, 0, numerator / denominator)


def yes_no_to_binary(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
        .fillna(0)
        .astype(int)
    )


# =============================================================================
# SECTION 3: LOAD RAW DATASETS
# =============================================================================
# Purpose:
# Import all raw customer, transaction, browsing, marketing,
# product, and review datasets.
#
# Objective:
# Consolidate data from multiple operational sources into the analytics
# pipeline while verifying that every required dataset is available.
# =============================================================================

def load_raw_datasets() -> dict:
    print_section("LOADING RAW DATASETS")

    files = {
        "customers": CUSTOMER_FILE,
        "sales": SALES_FILE,
        "browsing": BROWSING_FILE,
        "campaigns": CAMPAIGN_FILE,
        "products": PRODUCT_FILE,
        "reviews": REVIEW_FILE,
    }

    for file_path in files.values():
        validate_file(file_path)

    datasets = {name: pd.read_csv(path) for name, path in files.items()}

    for name, df in datasets.items():
        print_metric(f"{name.title()} rows", f"{len(df):,}")
        print_metric(f"{name.title()} columns", f"{df.shape[1]:,}")

    return datasets


# =============================================================================
# SECTION 4: DATA CLEANING
# =============================================================================
# Purpose:
# Standardize formats, convert data types, remove inconsistencies,
# and prepare each dataset for analysis.
#
# Objective:
# Improve overall data quality and ensure reliable downstream
# feature engineering and customer segmentation.
# =============================================================================

def clean_customer_master(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CLEANING CUSTOMER MASTER")

    df = df.copy()

    df["Join_Date"] = pd.to_datetime(df["Join_Date"], errors="coerce")

    binary_columns = ["Marketing_Opt_In", "Email_Opt_In"]

    for col in binary_columns:
        df[col] = yes_no_to_binary(df[col])

    df["Customer_Tenure_Days"] = (
        df["Join_Date"].max() - df["Join_Date"]
    ).dt.days.fillna(0)

    df["Customer_Tenure_Years"] = df["Customer_Tenure_Days"] / 365.25

    print_metric("Customer records cleaned", f"{len(df):,}")

    return df


def clean_sales_transactions(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CLEANING SALES TRANSACTIONS")

    df = df.copy()

    df["Purchase_Date"] = pd.to_datetime(df["Purchase_Date"], errors="coerce")

    df["Completed_Flag"] = (
        df["Order_Status"].astype(str).str.lower().eq("completed")
    ).astype(int)

    df["Cancelled_Flag"] = (
        df["Order_Status"].astype(str).str.lower().eq("cancelled")
    ).astype(int)

    df["Returned_Flag"] = (
        df["Order_Status"].astype(str).str.lower().eq("returned")
    ).astype(int)

    print_metric("Sales records cleaned", f"{len(df):,}")

    return df


def clean_browsing_history(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CLEANING BROWSING HISTORY")

    df = df.copy()

    df["Session_Date"] = pd.to_datetime(df["Session_Date"], errors="coerce")

    print_metric("Browsing records cleaned", f"{len(df):,}")

    return df


def clean_marketing_campaigns(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CLEANING MARKETING CAMPAIGNS")

    df = df.copy()

    df["Campaign_Start_Date"] = pd.to_datetime(
        df["Campaign_Start_Date"], errors="coerce"
    )

    df["Campaign_End_Date"] = pd.to_datetime(
        df["Campaign_End_Date"], errors="coerce"
    )

    print_metric("Campaign records cleaned", f"{len(df):,}")

    return df


def clean_product_reviews(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CLEANING PRODUCT REVIEWS")

    df = df.copy()

    df["Review_Date"] = pd.to_datetime(df["Review_Date"], errors="coerce")

    df["Verified_Purchase_Flag"] = yes_no_to_binary(df["Verified_Purchase"])
    df["Recommendation_Flag"] = yes_no_to_binary(df["Recommendation"])
    df["Company_Response_Flag"] = yes_no_to_binary(df["Response_From_Company"])

    df["Positive_Review_Flag"] = (
        df["Sentiment"].astype(str).str.lower().eq("positive")
    ).astype(int)

    df["Neutral_Review_Flag"] = (
        df["Sentiment"].astype(str).str.lower().eq("neutral")
    ).astype(int)

    df["Negative_Review_Flag"] = (
        df["Sentiment"].astype(str).str.lower().eq("negative")
    ).astype(int)

    print_metric("Review records cleaned", f"{len(df):,}")

    return df


# =============================================================================
# SECTION 5: FEATURE ENGINEERING AND CUSTOMER-LEVEL AGGREGATION
# =============================================================================
# Purpose:
# Transform transaction-level and event-level data into customer-level
# analytical features.
#
# Objective:
# Create meaningful behavioral, transactional, browsing,
# marketing, review, and product preference metrics that accurately
# describe each customer's purchasing behavior.
# =============================================================================

def aggregate_sales_features(df: pd.DataFrame) -> pd.DataFrame:
    print_section("AGGREGATING SALES FEATURES")

    sales = df.groupby("Customer_ID").agg(
        Sales_Total_Transactions=("Transaction_ID", "nunique"),
        Sales_Total_Orders=("Order_ID", "nunique"),
        Sales_Total_Quantity=("Quantity", "sum"),
        Sales_Total_Revenue_USD=("Revenue_USD", "sum"),
        Sales_Total_Cost_USD=("Cost_USD", "sum"),
        Sales_Total_Profit_USD=("Profit_USD", "sum"),
        Sales_Avg_Revenue_USD=("Revenue_USD", "mean"),
        Sales_Avg_Profit_USD=("Profit_USD", "mean"),
        Sales_Avg_Discount_Pct=("Discount_Pct", "mean"),
        Sales_Max_Revenue_USD=("Revenue_USD", "max"),
        Sales_Unique_Products=("Product_ID", "nunique"),
        Sales_Unique_Channels=("Sales_Channel", "nunique"),
        Sales_Unique_Payment_Methods=("Payment_Method", "nunique"),
        Sales_Unique_Shipping_Methods=("Shipping_Method", "nunique"),
        Sales_Completed_Orders=("Completed_Flag", "sum"),
        Sales_Cancelled_Orders=("Cancelled_Flag", "sum"),
        Sales_Returned_Orders=("Returned_Flag", "sum"),
        First_Purchase_Date=("Purchase_Date", "min"),
        Last_Purchase_Date=("Purchase_Date", "max"),
    ).reset_index()

    sales["Sales_Profit_Margin_Pct"] = (
        safe_divide(sales["Sales_Total_Profit_USD"], sales["Sales_Total_Revenue_USD"])
        * 100
    )

    sales["Sales_Completed_Order_Rate"] = (
        safe_divide(sales["Sales_Completed_Orders"], sales["Sales_Total_Transactions"])
        * 100
    )

    sales["Sales_Cancelled_Order_Rate"] = (
        safe_divide(sales["Sales_Cancelled_Orders"], sales["Sales_Total_Transactions"])
        * 100
    )

    sales["Sales_Returned_Order_Rate"] = (
        safe_divide(sales["Sales_Returned_Orders"], sales["Sales_Total_Transactions"])
        * 100
    )

    max_purchase_date = sales["Last_Purchase_Date"].max()

    sales["Days_Since_Last_Purchase"] = (
        max_purchase_date - sales["Last_Purchase_Date"]
    ).dt.days.fillna(0)

    sales["Purchase_Lifespan_Days"] = (
        sales["Last_Purchase_Date"] - sales["First_Purchase_Date"]
    ).dt.days.fillna(0)

    sales["Purchase_Frequency_Per_Month"] = safe_divide(
        sales["Sales_Total_Orders"],
        sales["Purchase_Lifespan_Days"] / 30,
    )

    sales = sales.drop(columns=["First_Purchase_Date", "Last_Purchase_Date"])

    print_metric("Sales customer records", f"{len(sales):,}")

    return sales


def aggregate_browsing_features(df: pd.DataFrame) -> pd.DataFrame:
    print_section("AGGREGATING BROWSING FEATURES")

    browsing = df.groupby("Customer_ID").agg(
        Browsing_Total_Sessions=("Session_ID", "nunique"),
        Browsing_Total_Pages_Viewed=("Pages_Viewed", "sum"),
        Browsing_Avg_Pages_Per_Session=("Pages_Viewed", "mean"),
        Browsing_Avg_Time_On_Page_Seconds=("Time_On_Page_Seconds", "mean"),
        Browsing_Avg_Session_Duration_Minutes=("Session_Duration_Minutes", "mean"),
        Browsing_Total_Add_To_Cart=("Added_To_Cart", "sum"),
        Browsing_Total_Remove_From_Cart=("Removed_From_Cart", "sum"),
        Browsing_Total_Wishlist_Add=("Wishlist_Add", "sum"),
        Browsing_Total_Checkout_Started=("Checkout_Started", "sum"),
        Browsing_Total_Purchase_Completed=("Purchase_Completed", "sum"),
        Browsing_Total_Bounces=("Bounce_Flag", "sum"),
        Browsing_Total_Conversion_Value_USD=("Conversion_Value_USD", "sum"),
        Browsing_Avg_Conversion_Value_USD=("Conversion_Value_USD", "mean"),
        Browsing_Unique_Products=("Product_ID", "nunique"),
        Browsing_Unique_Categories=("Category", "nunique"),
        Browsing_Unique_Devices=("Device_Type", "nunique"),
        Browsing_Unique_Traffic_Sources=("Traffic_Source", "nunique"),
        First_Session_Date=("Session_Date", "min"),
        Last_Session_Date=("Session_Date", "max"),
    ).reset_index()

    browsing["Browsing_Add_To_Cart_Rate"] = (
        safe_divide(
            browsing["Browsing_Total_Add_To_Cart"],
            browsing["Browsing_Total_Sessions"],
        )
        * 100
    )

    browsing["Browsing_Checkout_Rate"] = (
        safe_divide(
            browsing["Browsing_Total_Checkout_Started"],
            browsing["Browsing_Total_Sessions"],
        )
        * 100
    )

    browsing["Browsing_Purchase_Completion_Rate"] = (
        safe_divide(
            browsing["Browsing_Total_Purchase_Completed"],
            browsing["Browsing_Total_Sessions"],
        )
        * 100
    )

    browsing["Browsing_Bounce_Rate"] = (
        safe_divide(
            browsing["Browsing_Total_Bounces"],
            browsing["Browsing_Total_Sessions"],
        )
        * 100
    )

    browsing["Browsing_Cart_Abandonment_Rate"] = (
        safe_divide(
            browsing["Browsing_Total_Add_To_Cart"]
            - browsing["Browsing_Total_Purchase_Completed"],
            browsing["Browsing_Total_Add_To_Cart"],
        )
        * 100
    )

    max_session_date = browsing["Last_Session_Date"].max()

    browsing["Days_Since_Last_Session"] = (
        max_session_date - browsing["Last_Session_Date"]
    ).dt.days.fillna(0)

    browsing["Browsing_Lifespan_Days"] = (
        browsing["Last_Session_Date"] - browsing["First_Session_Date"]
    ).dt.days.fillna(0)

    browsing = browsing.drop(columns=["First_Session_Date", "Last_Session_Date"])

    print_metric("Browsing customer records", f"{len(browsing):,}")

    return browsing


def aggregate_campaign_features(df: pd.DataFrame) -> pd.DataFrame:
    print_section("AGGREGATING MARKETING CAMPAIGN FEATURES")

    campaign = df.groupby("Customer_ID").agg(
        Campaign_Total_Records=("Campaign_Record_ID", "nunique"),
        Campaign_Unique_Campaigns=("Campaign_ID", "nunique"),
        Campaign_Email_Opened=("Email_Opened", "sum"),
        Campaign_Email_Clicked=("Email_Clicked", "sum"),
        Campaign_Product_Viewed=("Product_Viewed", "sum"),
        Campaign_Added_To_Cart=("Added_To_Cart", "sum"),
        Campaign_Purchase_Completed=("Purchase_Completed", "sum"),
        Campaign_Total_Conversion_Value_USD=("Conversion_Value_USD", "sum"),
        Campaign_Total_Cost_USD=("Campaign_Cost_USD", "sum"),
        Campaign_Total_Revenue_USD=("Revenue_USD", "sum"),
        Campaign_Avg_ROI_Pct=("ROI_Pct", "mean"),
        Campaign_Avg_Discount_Pct=("Discount_Pct", "mean"),
        Campaign_Avg_Engagement_Score=("Engagement_Score", "mean"),
        Campaign_Unsubscribed=("Unsubscribed", "sum"),
        Campaign_Unique_Channels=("Campaign_Channel", "nunique"),
        Campaign_Unique_Devices=("Device_Type", "nunique"),
        First_Campaign_Date=("Campaign_Start_Date", "min"),
        Last_Campaign_Date=("Campaign_End_Date", "max"),
    ).reset_index()

    campaign["Campaign_Open_Rate"] = (
        safe_divide(campaign["Campaign_Email_Opened"], campaign["Campaign_Total_Records"])
        * 100
    )

    campaign["Campaign_Click_Rate"] = (
        safe_divide(campaign["Campaign_Email_Clicked"], campaign["Campaign_Total_Records"])
        * 100
    )

    campaign["Campaign_Conversion_Rate"] = (
        safe_divide(
            campaign["Campaign_Purchase_Completed"],
            campaign["Campaign_Total_Records"],
        )
        * 100
    )

    campaign["Campaign_Profit_USD"] = (
        campaign["Campaign_Total_Revenue_USD"] - campaign["Campaign_Total_Cost_USD"]
    )

    campaign["Campaign_ROI_Calculated_Pct"] = (
        safe_divide(campaign["Campaign_Profit_USD"], campaign["Campaign_Total_Cost_USD"])
        * 100
    )

    campaign["Campaign_Unsubscribe_Rate"] = (
        safe_divide(campaign["Campaign_Unsubscribed"], campaign["Campaign_Total_Records"])
        * 100
    )

    max_campaign_date = campaign["Last_Campaign_Date"].max()

    campaign["Days_Since_Last_Campaign"] = (
        max_campaign_date - campaign["Last_Campaign_Date"]
    ).dt.days.fillna(0)

    campaign["Campaign_Lifespan_Days"] = (
        campaign["Last_Campaign_Date"] - campaign["First_Campaign_Date"]
    ).dt.days.fillna(0)

    campaign = campaign.drop(columns=["First_Campaign_Date", "Last_Campaign_Date"])

    print_metric("Campaign customer records", f"{len(campaign):,}")

    return campaign


def aggregate_review_features(df: pd.DataFrame) -> pd.DataFrame:
    print_section("AGGREGATING REVIEW FEATURES")

    reviews = df.groupby("Customer_ID").agg(
        Review_Total_Reviews=("Review_ID", "nunique"),
        Review_Avg_Rating=("Rating", "mean"),
        Review_Min_Rating=("Rating", "min"),
        Review_Max_Rating=("Rating", "max"),
        Review_Total_Helpful_Votes=("Helpful_Votes", "sum"),
        Review_Avg_Helpful_Votes=("Helpful_Votes", "mean"),
        Review_Total_Images_Uploaded=("Images_Uploaded", "sum"),
        Review_Avg_Days_After_Purchase=("Days_After_Purchase", "mean"),
        Review_Avg_Length_Words=("Review_Length_Words", "mean"),
        Review_Verified_Purchases=("Verified_Purchase_Flag", "sum"),
        Review_Recommendations=("Recommendation_Flag", "sum"),
        Review_Company_Responses=("Company_Response_Flag", "sum"),
        Review_Positive_Count=("Positive_Review_Flag", "sum"),
        Review_Neutral_Count=("Neutral_Review_Flag", "sum"),
        Review_Negative_Count=("Negative_Review_Flag", "sum"),
        Review_Unique_Products=("Product_ID", "nunique"),
        First_Review_Date=("Review_Date", "min"),
        Last_Review_Date=("Review_Date", "max"),
    ).reset_index()

    reviews["Review_Verified_Purchase_Rate"] = (
        safe_divide(reviews["Review_Verified_Purchases"], reviews["Review_Total_Reviews"])
        * 100
    )

    reviews["Review_Recommendation_Rate"] = (
        safe_divide(reviews["Review_Recommendations"], reviews["Review_Total_Reviews"])
        * 100
    )

    reviews["Review_Positive_Rate"] = (
        safe_divide(reviews["Review_Positive_Count"], reviews["Review_Total_Reviews"])
        * 100
    )

    reviews["Review_Negative_Rate"] = (
        safe_divide(reviews["Review_Negative_Count"], reviews["Review_Total_Reviews"])
        * 100
    )

    max_review_date = reviews["Last_Review_Date"].max()

    reviews["Days_Since_Last_Review"] = (
        max_review_date - reviews["Last_Review_Date"]
    ).dt.days.fillna(0)

    reviews["Review_Lifespan_Days"] = (
        reviews["Last_Review_Date"] - reviews["First_Review_Date"]
    ).dt.days.fillna(0)

    reviews = reviews.drop(columns=["First_Review_Date", "Last_Review_Date"])

    print_metric("Review customer records", f"{len(reviews):,}")

    return reviews


def aggregate_product_preference_features(
    sales: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    print_section("AGGREGATING PRODUCT PREFERENCE FEATURES")

    product_cols = [
        "Product_ID",
        "Category",
        "Subcategory",
        "Brand",
        "Launch_Year",
        "RAM_GB",
        "Storage_GB",
        "Display_Size_Inches",
        "Battery_Hours",
        "Weight_kg",
        "Selling_Price_USD",
        "Profit_Margin_Pct",
        "Warranty_Years",
        "Customer_Rating",
    ]

    sales_product = sales.merge(
        products[product_cols],
        on="Product_ID",
        how="left",
    )

    product_pref = sales_product.groupby("Customer_ID").agg(
        Product_Unique_Categories=("Category", "nunique"),
        Product_Unique_Subcategories=("Subcategory", "nunique"),
        Product_Unique_Brands=("Brand", "nunique"),
        Product_Avg_Launch_Year=("Launch_Year", "mean"),
        Product_Avg_RAM_GB=("RAM_GB", "mean"),
        Product_Avg_Storage_GB=("Storage_GB", "mean"),
        Product_Avg_Display_Size_Inches=("Display_Size_Inches", "mean"),
        Product_Avg_Battery_Hours=("Battery_Hours", "mean"),
        Product_Avg_Weight_kg=("Weight_kg", "mean"),
        Product_Avg_Selling_Price_USD=("Selling_Price_USD", "mean"),
        Product_Avg_Profit_Margin_Pct=("Profit_Margin_Pct", "mean"),
        Product_Avg_Warranty_Years=("Warranty_Years", "mean"),
        Product_Avg_Customer_Rating=("Customer_Rating", "mean"),
    ).reset_index()

    print_metric("Product preference records", f"{len(product_pref):,}")

    return product_pref


# =============================================================================
# SECTION 6: MERGE CUSTOMER-LEVEL DATASET
# =============================================================================
# Purpose:
# Combine all engineered customer features into a single modeling dataset.
#
# Objective:
# Create one integrated customer profile that serves as the foundation
# for clustering and segmentation analyses.
# =============================================================================

def build_modeling_dataset(datasets: dict) -> pd.DataFrame:
    print_section("BUILDING CUSTOMER-LEVEL MODELING DATASET")

    customers = clean_customer_master(datasets["customers"])
    sales = clean_sales_transactions(datasets["sales"])
    browsing = clean_browsing_history(datasets["browsing"])
    campaigns = clean_marketing_campaigns(datasets["campaigns"])
    reviews = clean_product_reviews(datasets["reviews"])
    products = datasets["products"].copy()

    sales_features = aggregate_sales_features(sales)
    browsing_features = aggregate_browsing_features(browsing)
    campaign_features = aggregate_campaign_features(campaigns)
    review_features = aggregate_review_features(reviews)
    product_features = aggregate_product_preference_features(sales, products)

    modeling_df = customers.merge(sales_features, on="Customer_ID", how="left")
    modeling_df = modeling_df.merge(browsing_features, on="Customer_ID", how="left")
    modeling_df = modeling_df.merge(campaign_features, on="Customer_ID", how="left")
    modeling_df = modeling_df.merge(review_features, on="Customer_ID", how="left")
    modeling_df = modeling_df.merge(product_features, on="Customer_ID", how="left")

    numeric_cols = modeling_df.select_dtypes(include=[np.number]).columns
    object_cols = modeling_df.select_dtypes(include=["object"]).columns

    modeling_df[numeric_cols] = modeling_df[numeric_cols].fillna(0)

    for col in object_cols:
        modeling_df[col] = modeling_df[col].fillna("Unknown")

    print_metric("Final customer records", f"{len(modeling_df):,}")
    print_metric("Final columns", f"{modeling_df.shape[1]:,}")

    return modeling_df


# =============================================================================
# SECTION 7: CREATE ENGINEERED CUSTOMER KPIs
# =============================================================================
# Purpose:
# Derive higher-level business metrics from existing customer attributes.
#
# Objective:
# Generate composite indicators such as customer value,
# profitability, engagement, loyalty, conversion, and retention risk
# to enhance segmentation quality and business interpretation.
# =============================================================================

def create_engineered_kpis(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CREATING ENGINEERED CUSTOMER KPIS")

    df = df.copy()

    df["Total_Customer_Value_USD"] = (
        df["Sales_Total_Revenue_USD"]
        + df["Campaign_Total_Revenue_USD"]
        + df["Browsing_Total_Conversion_Value_USD"]
    )

    df["Total_Customer_Profit_USD"] = (
        df["Sales_Total_Profit_USD"] + df["Campaign_Profit_USD"]
    )

    df["Overall_Engagement_Score"] = (
        df["Website_Visits_Last_12M"]
        + df["Browsing_Total_Sessions"]
        + df["Campaign_Total_Records"]
        + df["Review_Total_Reviews"]
    )

    df["Digital_Conversion_Rate"] = (
        safe_divide(
            df["Sales_Total_Orders"]
            + df["Browsing_Total_Purchase_Completed"]
            + df["Campaign_Purchase_Completed"],
            df["Browsing_Total_Sessions"] + df["Campaign_Total_Records"],
        )
        * 100
    )

    df["Profitability_Score"] = (
        df["Total_Customer_Profit_USD"] * (1 - df["Return_Rate_Pct"] / 100)
    )

    df["Loyalty_Value_Index"] = (
        df["Loyalty_Points"]
        + df["Lifetime_Spend_USD"]
        + df["Satisfaction_Score"] * 1_000
    )

    df["Retention_Risk_Score"] = (
        df["Return_Rate_Pct"]
        + df["Days_Since_Last_Purchase"]
        + (5 - df["Satisfaction_Score"]) * 10
    )

    print_metric("Total Customer Value", "CREATED")
    print_metric("Total Customer Profit", "CREATED")
    print_metric("Overall Engagement Score", "CREATED")
    print_metric("Digital Conversion Rate", "CREATED")
    print_metric("Profitability Score", "CREATED")
    print_metric("Loyalty Value Index", "CREATED")
    print_metric("Retention Risk Score", "CREATED")

    return df


# =============================================================================
# SECTION 8: FEATURE SCALING
# =============================================================================
# Purpose:
# Standardize numerical variables using feature scaling.
#
# Objective:
# Ensure all segmentation variables contribute equally during
# distance-based clustering algorithms by removing differences in scale.
# =============================================================================

def create_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CREATING SCALED SEGMENTATION FEATURES")

    segmentation_features = [
        "Age",
        "Household_Size",
        "Annual_Income_USD",
        "Loyalty_Points",
        "Average_Order_Value_USD",
        "Orders_Last_12M",
        "Lifetime_Spend_USD",
        "Return_Rate_Pct",
        "Website_Visits_Last_12M",
        "Satisfaction_Score",
        "Customer_Tenure_Years",
        "Sales_Total_Transactions",
        "Sales_Total_Quantity",
        "Sales_Total_Revenue_USD",
        "Sales_Total_Profit_USD",
        "Sales_Avg_Discount_Pct",
        "Sales_Profit_Margin_Pct",
        "Sales_Completed_Order_Rate",
        "Sales_Returned_Order_Rate",
        "Days_Since_Last_Purchase",
        "Purchase_Frequency_Per_Month",
        "Browsing_Total_Sessions",
        "Browsing_Total_Pages_Viewed",
        "Browsing_Avg_Pages_Per_Session",
        "Browsing_Avg_Session_Duration_Minutes",
        "Browsing_Add_To_Cart_Rate",
        "Browsing_Checkout_Rate",
        "Browsing_Purchase_Completion_Rate",
        "Browsing_Bounce_Rate",
        "Browsing_Cart_Abandonment_Rate",
        "Campaign_Total_Records",
        "Campaign_Open_Rate",
        "Campaign_Click_Rate",
        "Campaign_Conversion_Rate",
        "Campaign_Total_Revenue_USD",
        "Campaign_Profit_USD",
        "Campaign_ROI_Calculated_Pct",
        "Campaign_Avg_Engagement_Score",
        "Review_Total_Reviews",
        "Review_Avg_Rating",
        "Review_Recommendation_Rate",
        "Review_Positive_Rate",
        "Review_Negative_Rate",
        "Product_Unique_Categories",
        "Product_Unique_Brands",
        "Product_Avg_RAM_GB",
        "Product_Avg_Storage_GB",
        "Product_Avg_Customer_Rating",
        "Total_Customer_Value_USD",
        "Total_Customer_Profit_USD",
        "Overall_Engagement_Score",
        "Digital_Conversion_Rate",
        "Profitability_Score",
        "Loyalty_Value_Index",
        "Retention_Risk_Score",
    ]

    for col in segmentation_features:
        if col not in df.columns:
            df[col] = 0

    feature_df = df[["Customer_ID"] + segmentation_features].copy()

    feature_df[segmentation_features] = (
        feature_df[segmentation_features]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(feature_df[segmentation_features])

    scaled_df = pd.DataFrame(scaled_values, columns=segmentation_features)
    scaled_df.insert(0, "Customer_ID", feature_df["Customer_ID"].values)

    print_metric("Scaled customer records", f"{len(scaled_df):,}")
    print_metric("Scaled segmentation features", f"{len(segmentation_features):,}")
    print_metric("Scaling method", "StandardScaler")

    return scaled_df


# =============================================================================
# SECTION 9: DATA DICTIONARY AND FEATURE SUMMARY
# =============================================================================
# Purpose:
# Document the prepared analytical dataset and summarize
# each modeling feature.
#
# Objective:
# Improve transparency, reproducibility, and understanding of the
# modeling variables before customer segmentation.
# =============================================================================

def create_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    print_section("CREATING DATA DICTIONARY")

    records = []

    for col in df.columns:
        if col.startswith("Sales_"):
            domain = "Sales Behavior"
        elif col.startswith("Browsing_"):
            domain = "Browsing Behavior"
        elif col.startswith("Campaign_"):
            domain = "Marketing Behavior"
        elif col.startswith("Review_"):
            domain = "Review Behavior"
        elif col.startswith("Product_"):
            domain = "Product Preference"
        elif col in [
            "Total_Customer_Value_USD",
            "Total_Customer_Profit_USD",
            "Overall_Engagement_Score",
            "Digital_Conversion_Rate",
            "Profitability_Score",
            "Loyalty_Value_Index",
            "Retention_Risk_Score",
        ]:
            domain = "Engineered KPI"
        else:
            domain = "Customer Profile"

        records.append(
            {
                "Column": col,
                "Domain": domain,
                "Data_Type": str(df[col].dtype),
                "Missing_Values": int(df[col].isna().sum()),
                "Unique_Values": int(df[col].nunique()),
            }
        )

    dictionary = pd.DataFrame(records)

    print_metric("Data dictionary rows", f"{len(dictionary):,}")

    return dictionary


def create_feature_summary(scaled_df: pd.DataFrame) -> pd.DataFrame:
    print_section("CREATING FEATURE SUMMARY")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]

    summary = scaled_df[feature_cols].describe().T.reset_index()
    summary = summary.rename(columns={"index": "Feature"})

    print_metric("Feature summary rows", f"{len(summary):,}")

    return summary


# =============================================================================
# SECTION 10: EXECUTIVE SUMMARY
# =============================================================================
# Purpose:
# Summarize the overall characteristics of the prepared customer dataset.
#
# Objective:
# Provide business stakeholders with a concise overview of the
# customer base, revenue, engagement, and modeling readiness prior
# to segmentation analysis.
# =============================================================================

def create_data_preparation_summary(df: pd.DataFrame) -> pd.DataFrame:
    print_section("DATA PREPARATION EXECUTIVE SUMMARY")

    summary = {
        "Total_Customers": len(df),
        "Total_Modeling_Columns": df.shape[1],
        "Total_Revenue_USD": df["Sales_Total_Revenue_USD"].sum(),
        "Total_Profit_USD": df["Sales_Total_Profit_USD"].sum(),
        "Average_Customer_Value_USD": df["Total_Customer_Value_USD"].mean(),
        "Average_Customer_Profit_USD": df["Total_Customer_Profit_USD"].mean(),
        "Average_Satisfaction_Score": df["Satisfaction_Score"].mean(),
        "Average_Loyalty_Points": df["Loyalty_Points"].mean(),
        "Average_Return_Rate_Pct": df["Return_Rate_Pct"].mean(),
        "Average_Digital_Conversion_Rate": df["Digital_Conversion_Rate"].mean(),
        "Average_Campaign_Conversion_Rate": df["Campaign_Conversion_Rate"].mean(),
        "Average_Review_Rating": df["Review_Avg_Rating"].mean(),
        "Customers_With_Sales": int((df["Sales_Total_Transactions"] > 0).sum()),
        "Customers_With_Browsing": int((df["Browsing_Total_Sessions"] > 0).sum()),
        "Customers_With_Campaigns": int((df["Campaign_Total_Records"] > 0).sum()),
        "Customers_With_Reviews": int((df["Review_Total_Reviews"] > 0).sum()),
    }

    for metric, value in summary.items():
        if isinstance(value, (int, np.integer)):
            print_metric(metric, f"{value:,}")
        else:
            print_metric(metric, f"{value:,.2f}")

    summary_df = pd.DataFrame(
        [{"Metric": metric, "Value": value} for metric, value in summary.items()]
    )

    return summary_df


# =============================================================================
# SECTION 11: SAVE OUTPUT FILES
# =============================================================================
# Purpose:
# Export all processed datasets and supporting documentation.
#
# Objective:
# Preserve clean, reusable datasets that will serve as inputs for
# diagnostics, clustering, customer targeting, and executive reporting.
# =============================================================================

def save_outputs(
    modeling_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
    data_dictionary: pd.DataFrame,
    data_summary: pd.DataFrame,
    feature_summary: pd.DataFrame,
) -> None:
    print_section("SAVING OUTPUT FILES")

    modeling_df.to_csv(MODELING_DATASET_FILE, index=False)
    scaled_df.to_csv(SCALED_FEATURES_FILE, index=False)
    data_dictionary.to_csv(DATA_DICTIONARY_FILE, index=False)
    data_summary.to_csv(SUMMARY_FILE, index=False)
    feature_summary.to_csv(FEATURE_SUMMARY_FILE, index=False)


    # Display project-relative output locations
    print_metric(
        "Modeling Dataset",
        r"\data\processed\customer_segmentation_modeling_dataset.csv")

    print_metric(
        "Scaled Features",
        r"\data\processed\customer_segmentation_scaled_features.csv")

    print_metric(
        "Data Dictionary",
        r"\data\processed\customer_segmentation_data_dictionary.csv")

    print_metric(
        "Preparation Summary",
        r"\data\processed\data_preparation_summary.csv")

    print_metric(
        "Feature Summary",
        r"\data\processed\customer_segmentation_feature_summary.csv")


# =============================================================================
# SECTION 12: MAIN EXECUTION
# =============================================================================
# Purpose:
# Execute the complete data preparation workflow.
#
# Objective:
# Produce a fully validated, feature-engineered, and standardized
# customer segmentation dataset that is ready for clustering analysis.
# =============================================================================

def main() -> None:
    print_section("CUSTOMER SEGMENTATION DATA PREPARATION STARTED")

    datasets = load_raw_datasets()

    modeling_df = build_modeling_dataset(datasets)
    modeling_df = create_engineered_kpis(modeling_df)

    scaled_df = create_scaled_features(modeling_df)
    data_dictionary = create_data_dictionary(modeling_df)
    feature_summary = create_feature_summary(scaled_df)
    data_summary = create_data_preparation_summary(modeling_df)

    save_outputs(
        modeling_df=modeling_df,
        scaled_df=scaled_df,
        data_dictionary=data_dictionary,
        data_summary=data_summary,
        feature_summary=feature_summary,
    )

    print("="*80)
    print_section("PROCESS COMPLETED")
    print_metric("Status", "SUCCESS")
    print_metric("Next Script", "python src/02_segmentation_diagnostics.py")


if __name__ == "__main__":
    main()