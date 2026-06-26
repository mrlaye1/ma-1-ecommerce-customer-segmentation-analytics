# =============================================================================
# Project : 1- ecommerce-customer-segmentation-analytics
# File    : 04_customer_targeting.py
# Purpose : Profile final customer segments and create targeting recommendations
# Author  : Abdoulaye Diop
# =============================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: PROJECT CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
CLUSTERING_DIR = RESULTS_DIR / "clustering"
TARGETING_DIR = RESULTS_DIR / "targeting"

FIGURES_DIR = PROJECT_ROOT / "figures"
TARGETING_FIGURES_DIR = FIGURES_DIR / "targeting"

TARGETING_DIR.mkdir(parents=True, exist_ok=True)
TARGETING_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FINAL_SEGMENTS_FILE = CLUSTERING_DIR / "final_customer_segments.csv"
FINAL_PROFILES_FILE = CLUSTERING_DIR / "final_segment_profiles.csv"
MODEL_COMPARISON_FILE = CLUSTERING_DIR / "clustering_model_comparison.csv"

CUSTOMER_TARGETING_SUMMARY_FILE = TARGETING_DIR / "customer_targeting_summary.csv"
DEMOGRAPHIC_ANALYSIS_FILE = TARGETING_DIR / "demographic_analysis.csv"
BEHAVIORAL_ANALYSIS_FILE = TARGETING_DIR / "behavioral_analysis.csv"
PRODUCT_PREFERENCE_ANALYSIS_FILE = TARGETING_DIR / "product_preference_analysis.csv"
MARKETING_RECOMMENDATIONS_FILE = TARGETING_DIR / "marketing_recommendations.csv"
SEGMENT_IDENTITY_MATRIX_FILE = TARGETING_DIR / "segment_identity_matrix.csv"

SEGMENT_SIZE_CHART_FILE = TARGETING_FIGURES_DIR / "segment_size_distribution.html"
SEGMENT_VALUE_PROFIT_FILE = TARGETING_FIGURES_DIR / "segment_value_profit.html"
SEGMENT_RESOURCE_ALLOCATION_FILE = TARGETING_FIGURES_DIR / "marketing_resource_allocation.html"
SEGMENT_IDENTITY_SCORECARD_FILE = TARGETING_FIGURES_DIR / "segment_identity_scorecard.html"
SEGMENT_CROSSTAB_HEATMAP_FILE = TARGETING_FIGURES_DIR / "segment_crosstab_heatmap.html"
CUSTOMER_TARGETING_DASHBOARD_FILE = TARGETING_FIGURES_DIR / "customer_targeting_dashboard.html"


# =============================================================================
# SECTION 2: HELPER FUNCTIONS
# =============================================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_metric(label: str, value) -> None:
    print(f"{label:<45}: {value}")


def print_purpose_objective(purpose: str, objective: str) -> None:
    print(f"\nPurpose   : {purpose}")
    print(f"Objective : {objective}\n")


def print_step(message: str) -> None:
    print(f"- {message}")


def project_path(path: Path) -> str:
    return "\\" + str(path.relative_to(PROJECT_ROOT)).replace("/", "\\")


def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {project_path(path)}")


def section_completed(section_number: int, next_step: str) -> None:
    print()
    print(f"Section {section_number} completed successfully.")
    print_metric("Next Step", next_step)
    print_section(f"SECTION {section_number} COMPLETED")


def round_numeric_columns(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].round(decimals)
    return df


def print_table_preview(title: str, df: pd.DataFrame, rows: int = 10) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(round_numeric_columns(df.head(rows), 3).to_string(index=False))


def dataframe_to_html_table(df: pd.DataFrame, max_rows: int = 10) -> str:
    return (
        round_numeric_columns(df.head(max_rows), 3)
        .to_html(index=False, classes="data-table")
    )


def safe_mode(series: pd.Series) -> str:
    if series.empty or series.dropna().empty:
        return "Unknown"
    return str(series.mode().iloc[0])


def percentile_score(values: pd.Series) -> pd.Series:
    if values.nunique(dropna=True) <= 1:
        return pd.Series([50.0] * len(values), index=values.index)
    return values.rank(pct=True) * 100


def inverse_percentile_score(values: pd.Series) -> pd.Series:
    return 100 - percentile_score(values)


def score_to_level(score: float) -> str:
    if score >= 85:
        return "Very High"
    if score >= 70:
        return "High"
    if score >= 50:
        return "Medium"
    if score >= 30:
        return "Low"
    return "Very Low"


def risk_to_level(score: float) -> str:
    if score >= 75:
        return "High"
    if score >= 50:
        return "Medium"
    if score >= 25:
        return "Low-Medium"
    return "Low"


def priority_to_allocation(priority: str) -> str:
    mapping = {
        "High": "Immediate Investment",
        "Medium": "Growth Investment",
        "Low": "Maintenance / Low-Cost Automation",
    }
    return mapping.get(priority, "Maintenance")


def sort_priority(df: pd.DataFrame) -> pd.DataFrame:
    priority_order = {"High": 1, "Medium": 2, "Low": 3}
    df = df.copy()
    df["Priority_Order"] = df["Priority_Level"].map(priority_order).fillna(9)
    df = df.sort_values(["Priority_Order", "Customers"], ascending=[True, False])
    return df.drop(columns=["Priority_Order"])


# =============================================================================
# SECTION 3: LOAD CLUSTERING OUTPUTS
# =============================================================================

def load_clustering_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 3: LOAD CLUSTERING OUTPUTS")

    print_purpose_objective(
        purpose="Load final customer segmentation outputs from the clustering stage.",
        objective="Use selected model outputs and segment assignments as the foundation for targeting analysis.",
    )

    validate_file(FINAL_SEGMENTS_FILE)
    validate_file(FINAL_PROFILES_FILE)
    validate_file(MODEL_COMPARISON_FILE)

    print_step("Loading final customer segments...")
    final_segments = pd.read_csv(FINAL_SEGMENTS_FILE)

    print_step("Loading final segment profiles...")
    segment_profiles = pd.read_csv(FINAL_PROFILES_FILE)

    print_step("Loading clustering model comparison...")
    model_comparison = pd.read_csv(MODEL_COMPARISON_FILE)

    print()
    print_metric("Final Customer Segments", project_path(FINAL_SEGMENTS_FILE))
    print_metric("Customer Records", f"{len(final_segments):,}")
    print_metric("Final Segments", f"{final_segments['Final_Segment'].nunique():,}")
    print_metric("Selected Model", final_segments["Selected_Model"].iloc[0])
    print_metric("Selected k", f"k={int(final_segments['Selected_k'].iloc[0])}")

    section_completed(3, "Enterprise Segment Identity Framework")

    return final_segments, segment_profiles, model_comparison


# =============================================================================
# SECTION 4: ENTERPRISE SEGMENT IDENTITY FRAMEWORK
# =============================================================================

def create_segment_identity_matrix(final_segments: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 4: ENTERPRISE SEGMENT IDENTITY FRAMEWORK")

    print_purpose_objective(
        purpose="Create business-ready segment names using a multi-dimensional scorecard.",
        objective="Replace simple threshold naming with transparent value, loyalty, engagement, satisfaction, premium, and risk dimensions.",
    )

    print_step("Aggregating segment-level business metrics...")

    df = final_segments.copy()
    group_cols = ["Final_Segment"]

    metric_map = {
        "Customers": ("Customer_ID", "count"),
        "Avg_Customer_Value_USD": ("Total_Customer_Value_USD", "mean"),
        "Avg_Customer_Profit_USD": ("Total_Customer_Profit_USD", "mean"),
        "Avg_Loyalty_Points": ("Loyalty_Points", "mean"),
        "Avg_Purchase_Frequency": ("Purchase_Frequency_Per_Month", "mean"),
        "Avg_Engagement_Score": ("Overall_Engagement_Score", "mean"),
        "Avg_Digital_Conversion": ("Digital_Conversion_Rate", "mean"),
        "Avg_Campaign_Conversion": ("Campaign_Conversion_Rate", "mean"),
        "Avg_Satisfaction_Score": ("Satisfaction_Score", "mean"),
        "Avg_Review_Rating": ("Review_Avg_Rating", "mean"),
        "Avg_Retention_Risk": ("Retention_Risk_Score", "mean"),
        "Avg_Days_Since_Last_Purchase": ("Days_Since_Last_Purchase", "mean"),
        "Avg_Product_Price_USD": ("Product_Avg_Selling_Price_USD", "mean"),
        "Avg_Product_Rating": ("Product_Avg_Customer_Rating", "mean"),
    }

    available_metric_map = {
        output_name: input_tuple
        for output_name, input_tuple in metric_map.items()
        if input_tuple[0] in df.columns
    }

    identity = df.groupby(group_cols).agg(**available_metric_map).reset_index()

    identity["Customer_Share_Pct"] = (
        identity["Customers"] / identity["Customers"].sum() * 100
    )

    print_step("Calculating dimension scores...")

    identity["Value_Score"] = percentile_score(
        identity.get("Avg_Customer_Value_USD", pd.Series([0] * len(identity)))
    )

    identity["Profit_Score"] = percentile_score(
        identity.get("Avg_Customer_Profit_USD", pd.Series([0] * len(identity)))
    )

    identity["Loyalty_Score"] = percentile_score(
        identity.get("Avg_Loyalty_Points", pd.Series([0] * len(identity)))
    )

    if "Avg_Purchase_Frequency" in identity.columns:
        identity["Loyalty_Score"] = (
            identity["Loyalty_Score"]
            + percentile_score(identity["Avg_Purchase_Frequency"])
        ) / 2

    engagement_components = []

    for col in ["Avg_Engagement_Score", "Avg_Digital_Conversion", "Avg_Campaign_Conversion"]:
        if col in identity.columns:
            engagement_components.append(percentile_score(identity[col]))

    if engagement_components:
        identity["Engagement_Score"] = pd.concat(engagement_components, axis=1).mean(axis=1)
    else:
        identity["Engagement_Score"] = 50.0

    satisfaction_components = []

    for col in ["Avg_Satisfaction_Score", "Avg_Review_Rating"]:
        if col in identity.columns:
            satisfaction_components.append(percentile_score(identity[col]))

    if satisfaction_components:
        identity["Satisfaction_Scorecard"] = pd.concat(satisfaction_components, axis=1).mean(axis=1)
    else:
        identity["Satisfaction_Scorecard"] = 50.0

    risk_components = []

    if "Avg_Retention_Risk" in identity.columns:
        risk_components.append(percentile_score(identity["Avg_Retention_Risk"]))

    if "Avg_Days_Since_Last_Purchase" in identity.columns:
        risk_components.append(percentile_score(identity["Avg_Days_Since_Last_Purchase"]))

    if risk_components:
        identity["Risk_Score"] = pd.concat(risk_components, axis=1).mean(axis=1)
    else:
        identity["Risk_Score"] = 50.0

    premium_components = []

    for col in ["Avg_Product_Price_USD", "Avg_Product_Rating"]:
        if col in identity.columns:
            premium_components.append(percentile_score(identity[col]))

    if premium_components:
        identity["Premium_Preference_Score"] = pd.concat(premium_components, axis=1).mean(axis=1)
    else:
        identity["Premium_Preference_Score"] = 50.0

    identity["Business_Score"] = (
        0.25 * identity["Value_Score"]
        + 0.20 * identity["Profit_Score"]
        + 0.15 * identity["Loyalty_Score"]
        + 0.15 * identity["Engagement_Score"]
        + 0.10 * identity["Satisfaction_Scorecard"]
        + 0.10 * identity["Premium_Preference_Score"]
        + 0.05 * (100 - identity["Risk_Score"])
    )

    print_step("Assigning business segment names and personas...")

    identity = identity.sort_values("Business_Score", ascending=False).reset_index(drop=True)

    used_names = set()
    names = []
    personas = []
    objectives = []
    lifecycle_stages = []
    revenue_potential = []
    retention_risk_level = []

    for _, row in identity.iterrows():
        value_level = score_to_level(row["Value_Score"])
        engagement_level = score_to_level(row["Engagement_Score"])
        loyalty_level = score_to_level(row["Loyalty_Score"])
        risk_level = risk_to_level(row["Risk_Score"])
        premium_level = score_to_level(row["Premium_Preference_Score"])

        if row["Business_Score"] >= 80 and row["Loyalty_Score"] >= 65:
            name = "VIP Brand Advocates"
            persona = "High-value customers with strong loyalty, profitability, and premium purchasing behavior."
            objective = "Protect and grow revenue through exclusivity, loyalty rewards, and premium experiences."
            lifecycle = "Loyal"
        elif row["Engagement_Score"] >= 70 and row["Value_Score"] >= 50:
            name = "Digital Growth Customers"
            persona = "Highly engaged customers with strong digital activity and growth potential."
            objective = "Increase basket size and conversion through personalized recommendations and cross-sell campaigns."
            lifecycle = "Growing"
        elif row["Risk_Score"] >= 70:
            name = "At-Risk Customers"
            persona = "Customers showing elevated retention risk, reduced recency, or declining engagement."
            objective = "Reduce churn through win-back campaigns, service recovery, and targeted incentives."
            lifecycle = "At-Risk"
        elif row["Value_Score"] < 45 and row["Engagement_Score"] < 55:
            name = "Occasional Value Seekers"
            persona = "Lower-value customers with limited purchase frequency and moderate engagement."
            objective = "Use low-cost automation, promotional nudges, and simple product recommendations."
            lifecycle = "Occasional"
        elif row["Loyalty_Score"] >= 60:
            name = "Core Repeat Customers"
            persona = "Reliable customers with repeat behavior and moderate-to-strong loyalty indicators."
            objective = "Strengthen repeat purchases through loyalty programs, bundles, and lifecycle communications."
            lifecycle = "Mature"
        elif premium_level in ["High", "Very High"]:
            name = "Premium Potential Customers"
            persona = "Customers with signs of premium product preference but room to deepen loyalty and value."
            objective = "Grow premium product adoption through curated offers and product education."
            lifecycle = "Growth"
        else:
            name = "Core Repeat Customers"
            persona = "Mainstream customers with stable behavior and moderate business value."
            objective = "Maintain engagement and increase purchase frequency through relevant offers."
            lifecycle = "Core"

        original_name = name
        counter = 2
        while name in used_names:
            name = f"{original_name} {counter}"
            counter += 1

        used_names.add(name)

        names.append(name)
        personas.append(persona)
        objectives.append(objective)
        lifecycle_stages.append(lifecycle)
        revenue_potential.append(value_level)
        retention_risk_level.append(risk_level)

    identity["Business_Segment_Name"] = names
    identity["Segment_Persona"] = personas
    identity["Primary_Business_Objective"] = objectives
    identity["Customer_Lifecycle_Stage"] = lifecycle_stages
    identity["Revenue_Potential"] = revenue_potential
    identity["Retention_Risk_Level"] = retention_risk_level

    identity["Priority_Score"] = (
        0.40 * identity["Value_Score"]
        + 0.25 * identity["Profit_Score"]
        + 0.20 * identity["Risk_Score"]
        + 0.15 * identity["Business_Score"]
    )

    

    priority_rank = identity["Priority_Score"].rank(method="first", ascending=True)

    if len(identity) >= 3:
        identity["Priority_Level"] = pd.qcut(
            priority_rank,
            q=3,
            labels=["Low", "Medium", "High"],
            duplicates="drop",
        ).astype(str)

    elif len(identity) == 2:
        identity["Priority_Level"] = pd.qcut(
            priority_rank,
            q=2,
            labels=["Low", "High"],
            duplicates="drop",
        ).astype(str)

    else:
        identity["Priority_Level"] = "High"

    identity["Marketing_Resource_Allocation"] = identity["Priority_Level"].apply(
        priority_to_allocation
    )

    identity = round_numeric_columns(identity, 3)

    segment_name_map = dict(zip(identity["Final_Segment"], identity["Business_Segment_Name"]))
    persona_map = dict(zip(identity["Final_Segment"], identity["Segment_Persona"]))
    objective_map = dict(zip(identity["Final_Segment"], identity["Primary_Business_Objective"]))
    priority_map = dict(zip(identity["Final_Segment"], identity["Priority_Level"]))
    allocation_map = dict(zip(identity["Final_Segment"], identity["Marketing_Resource_Allocation"]))
    lifecycle_map = dict(zip(identity["Final_Segment"], identity["Customer_Lifecycle_Stage"]))
    revenue_map = dict(zip(identity["Final_Segment"], identity["Revenue_Potential"]))
    risk_map = dict(zip(identity["Final_Segment"], identity["Retention_Risk_Level"]))

    final_segments = df.copy()
    final_segments["Business_Segment_Name"] = final_segments["Final_Segment"].map(segment_name_map)
    final_segments["Segment_Persona"] = final_segments["Final_Segment"].map(persona_map)
    final_segments["Primary_Business_Objective"] = final_segments["Final_Segment"].map(objective_map)
    final_segments["Priority_Level"] = final_segments["Final_Segment"].map(priority_map)
    final_segments["Marketing_Resource_Allocation"] = final_segments["Final_Segment"].map(allocation_map)
    final_segments["Customer_Lifecycle_Stage"] = final_segments["Final_Segment"].map(lifecycle_map)
    final_segments["Revenue_Potential"] = final_segments["Final_Segment"].map(revenue_map)
    final_segments["Retention_Risk_Level"] = final_segments["Final_Segment"].map(risk_map)

    print_table_preview("SEGMENT IDENTITY MATRIX PREVIEW", identity, rows=10)

    section_completed(4, "Demographic Analysis")

    return final_segments, identity


# =============================================================================
# SECTION 5: DEMOGRAPHIC ANALYSIS
# =============================================================================

def create_demographic_analysis(final_segments: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 5: DEMOGRAPHIC ANALYSIS")

    print_purpose_objective(
        purpose="Analyze customer demographics by segment.",
        objective="Identify how age, income, household size, geography, and profile variables differ across segments.",
    )

    group_cols = ["Final_Segment", "Business_Segment_Name"]

    demographic_metrics = {
        "Customers": ("Customer_ID", "count"),
        "Avg_Age": ("Age", "mean"),
        "Avg_Annual_Income_USD": ("Annual_Income_USD", "mean"),
        "Avg_Household_Size": ("Household_Size", "mean"),
        "Avg_Customer_Tenure_Years": ("Customer_Tenure_Years", "mean"),
        "Avg_Loyalty_Points": ("Loyalty_Points", "mean"),
        "Avg_Satisfaction_Score": ("Satisfaction_Score", "mean"),
    }

    available_metrics = {
        key: value for key, value in demographic_metrics.items()
        if value[0] in final_segments.columns
    }

    demographic = final_segments.groupby(group_cols).agg(**available_metrics).reset_index()
    demographic["Customer_Share_Pct"] = demographic["Customers"] / demographic["Customers"].sum() * 100

    for source_col, output_col in {
        "Gender": "Most_Common_Gender",
        "City": "Top_City",
        "Occupation": "Top_Occupation",
        "Loyalty_Tier": "Top_Loyalty_Tier",
    }.items():
        if source_col in final_segments.columns:
            mode_summary = (
                final_segments.groupby(group_cols)[source_col]
                .agg(lambda x: safe_mode(x))
                .reset_index()
                .rename(columns={source_col: output_col})
            )
            demographic = demographic.merge(mode_summary, on=group_cols, how="left")

    demographic = round_numeric_columns(demographic, 3)

    print_table_preview("DEMOGRAPHIC ANALYSIS PREVIEW", demographic, rows=10)

    section_completed(5, "Behavioral Analysis")

    return demographic


# =============================================================================
# SECTION 6: BEHAVIORAL ANALYSIS
# =============================================================================

def create_behavioral_analysis(final_segments: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 6: BEHAVIORAL ANALYSIS")

    print_purpose_objective(
        purpose="Analyze purchasing, browsing, campaign, review, value, and risk behavior by segment.",
        objective="Identify behavioral traits that support marketing targeting and customer strategy.",
    )

    group_cols = ["Final_Segment", "Business_Segment_Name"]

    behavior_cols = [
        "Sales_Total_Revenue_USD",
        "Sales_Total_Profit_USD",
        "Sales_Total_Transactions",
        "Sales_Total_Orders",
        "Sales_Avg_Revenue_USD",
        "Sales_Avg_Profit_USD",
        "Sales_Profit_Margin_Pct",
        "Sales_Completed_Order_Rate",
        "Sales_Returned_Order_Rate",
        "Purchase_Frequency_Per_Month",
        "Days_Since_Last_Purchase",
        "Browsing_Total_Sessions",
        "Browsing_Total_Pages_Viewed",
        "Browsing_Avg_Session_Duration_Minutes",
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
        "Review_Total_Reviews",
        "Review_Avg_Rating",
        "Review_Positive_Rate",
        "Review_Negative_Rate",
        "Total_Customer_Value_USD",
        "Total_Customer_Profit_USD",
        "Overall_Engagement_Score",
        "Digital_Conversion_Rate",
        "Profitability_Score",
        "Loyalty_Value_Index",
        "Retention_Risk_Score",
    ]

    available_cols = [col for col in behavior_cols if col in final_segments.columns]

    behavioral = final_segments.groupby(group_cols)[available_cols].mean().reset_index()
    behavioral = round_numeric_columns(behavioral, 3)

    print_table_preview("BEHAVIORAL ANALYSIS PREVIEW", behavioral, rows=10)

    section_completed(6, "Product Preference Analysis")

    return behavioral


# =============================================================================
# SECTION 7: PRODUCT PREFERENCE ANALYSIS
# =============================================================================

def create_product_preference_analysis(final_segments: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 7: PRODUCT PREFERENCE ANALYSIS")

    print_purpose_objective(
        purpose="Analyze product and brand preferences by segment.",
        objective="Identify which product categories, brands, and product attributes are relevant for each segment.",
    )

    group_cols = ["Final_Segment", "Business_Segment_Name"]

    product_cols = [
        "Product_Unique_Categories",
        "Product_Unique_Subcategories",
        "Product_Unique_Brands",
        "Product_Avg_Launch_Year",
        "Product_Avg_RAM_GB",
        "Product_Avg_Storage_GB",
        "Product_Avg_Display_Size_Inches",
        "Product_Avg_Battery_Hours",
        "Product_Avg_Weight_kg",
        "Product_Avg_Selling_Price_USD",
        "Product_Avg_Profit_Margin_Pct",
        "Product_Avg_Warranty_Years",
        "Product_Avg_Customer_Rating",
    ]

    available_cols = [col for col in product_cols if col in final_segments.columns]

    product = final_segments.groupby(group_cols)[available_cols].mean().reset_index()
    product = round_numeric_columns(product, 3)

    print_table_preview("PRODUCT PREFERENCE ANALYSIS PREVIEW", product, rows=10)

    section_completed(7, "Crosstab Targeting Analysis")

    return product


# =============================================================================
# SECTION 8: CROSSTAB TARGETING ANALYSIS
# =============================================================================

def create_crosstab_analysis(final_segments: pd.DataFrame) -> dict:
    print_section("SECTION 8: CROSSTAB TARGETING ANALYSIS")

    print_purpose_objective(
        purpose="Create crosstab tables by segment.",
        objective="Identify which demographic, loyalty, income, age, spend, and risk groups are concentrated in each segment.",
    )

    crosstabs = {}
    df = final_segments.copy()

    if "Age" in df.columns:
        df["Age_Band"] = pd.cut(
            df["Age"],
            bins=[0, 24, 34, 44, 54, 64, np.inf],
            labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            include_lowest=True,
        )

    if "Annual_Income_USD" in df.columns:
        df["Income_Band"] = pd.cut(
            df["Annual_Income_USD"],
            bins=[0, 40000, 70000, 100000, 150000, np.inf],
            labels=["<$40K", "$40K-$70K", "$70K-$100K", "$100K-$150K", "$150K+"],
            include_lowest=True,
        )

    if "Lifetime_Spend_USD" in df.columns:
        df["Spend_Band"] = pd.qcut(
            df["Lifetime_Spend_USD"],
            q=4,
            labels=["Low Spend", "Medium Spend", "High Spend", "Very High Spend"],
            duplicates="drop",
        )

    if "Retention_Risk_Score" in df.columns:
        df["Retention_Risk_Band"] = pd.qcut(
            df["Retention_Risk_Score"],
            q=4,
            labels=["Low Risk", "Moderate Risk", "High Risk", "Very High Risk"],
            duplicates="drop",
        )

    possible = {
        "segment_gender_crosstab": "Gender",
        "segment_occupation_crosstab": "Occupation",
        "segment_city_crosstab": "City",
        "segment_loyalty_tier_crosstab": "Loyalty_Tier",
        "segment_income_band_crosstab": "Income_Band",
        "segment_age_band_crosstab": "Age_Band",
        "segment_spend_band_crosstab": "Spend_Band",
        "segment_retention_risk_band_crosstab": "Retention_Risk_Band",
    }

    for output_name, column in possible.items():
        if column in df.columns:
            print_step(f"Creating crosstab for {column}...")
            crosstab = pd.crosstab(
                index=df["Business_Segment_Name"],
                columns=df[column],
                normalize="index",
            ) * 100
            crosstab = crosstab.round(3).reset_index()
            crosstabs[output_name] = crosstab
            print_table_preview(f"{output_name.upper()} PREVIEW", crosstab, rows=10)

    print_metric("Crosstab Tables Created", f"{len(crosstabs):,}")

    section_completed(8, "Marketing Recommendations")

    return crosstabs


# =============================================================================
# SECTION 9: MARKETING RECOMMENDATIONS
# =============================================================================

def create_marketing_recommendations(
    demographic_analysis: pd.DataFrame,
    behavioral_analysis: pd.DataFrame,
    segment_identity: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 9: MARKETING RECOMMENDATIONS")

    print_purpose_objective(
        purpose="Create actionable marketing recommendations for each segment.",
        objective="Translate segment identity and behavior into retention, growth, loyalty, and win-back strategies.",
    )

    base_cols = [
        "Final_Segment",
        "Business_Segment_Name",
        "Customers",
        "Customer_Share_Pct",
    ]

    recommendations = demographic_analysis[base_cols].copy()

    behavior_cols = [
        "Total_Customer_Value_USD",
        "Total_Customer_Profit_USD",
        "Overall_Engagement_Score",
        "Retention_Risk_Score",
        "Campaign_Conversion_Rate",
        "Digital_Conversion_Rate",
        "Satisfaction_Score",
    ]

    available_behavior_cols = [col for col in behavior_cols if col in behavioral_analysis.columns]

    recommendations = recommendations.merge(
        behavioral_analysis[
            ["Final_Segment", "Business_Segment_Name"] + available_behavior_cols
        ],
        on=["Final_Segment", "Business_Segment_Name"],
        how="left",
    )

    identity_cols = [
        "Final_Segment",
        "Segment_Persona",
        "Primary_Business_Objective",
        "Customer_Lifecycle_Stage",
        "Revenue_Potential",
        "Retention_Risk_Level",
        "Priority_Level",
        "Marketing_Resource_Allocation",
        "Business_Score",
        "Priority_Score",
    ]

    recommendations = recommendations.merge(
        segment_identity[[col for col in identity_cols if col in segment_identity.columns]],
        on="Final_Segment",
        how="left",
    )

    recommendations["Primary_Strategy"] = recommendations["Primary_Business_Objective"]

    recommendations["Recommended_Action"] = recommendations["Marketing_Resource_Allocation"].map(
        {
            "Immediate Investment": "Prioritize personalized offers, premium retention, lifecycle automation, and direct campaign investment.",
            "Growth Investment": "Use targeted upsell, cross-sell, loyalty-building, and engagement campaigns.",
            "Maintenance / Low-Cost Automation": "Use efficient automated campaigns, promotions, and low-cost reactivation nudges.",
        }
    ).fillna("Use targeted campaigns aligned with segment value and risk.")

    recommendations = sort_priority(recommendations)
    recommendations = round_numeric_columns(recommendations, 3)

    print_table_preview("MARKETING RECOMMENDATIONS PREVIEW", recommendations, rows=10)

    section_completed(9, "Customer Targeting Summary")

    return recommendations


# =============================================================================
# SECTION 10: CUSTOMER TARGETING SUMMARY
# =============================================================================

def create_customer_targeting_summary(recommendations: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 10: CUSTOMER TARGETING SUMMARY")

    print_purpose_objective(
        purpose="Create an executive summary of customer targeting outputs.",
        objective="Provide a concise segment-level overview for dashboarding and marketing decisions.",
    )

    cols = [
        "Final_Segment",
        "Business_Segment_Name",
        "Customers",
        "Customer_Share_Pct",
        "Priority_Level",
        "Marketing_Resource_Allocation",
        "Customer_Lifecycle_Stage",
        "Revenue_Potential",
        "Retention_Risk_Level",
        "Total_Customer_Value_USD",
        "Total_Customer_Profit_USD",
        "Overall_Engagement_Score",
        "Retention_Risk_Score",
        "Business_Score",
        "Priority_Score",
        "Primary_Strategy",
        "Recommended_Action",
    ]

    available_cols = [col for col in cols if col in recommendations.columns]

    summary = recommendations[available_cols].copy()
    summary = sort_priority(summary)
    summary = round_numeric_columns(summary, 3)

    print_table_preview("CUSTOMER TARGETING SUMMARY PREVIEW", summary, rows=10)

    section_completed(10, "Create Customer Targeting Dashboard")

    return summary


# =============================================================================
# SECTION 11: CREATE CUSTOMER TARGETING DASHBOARD
# =============================================================================

def create_customer_targeting_dashboard(
    demographic_analysis: pd.DataFrame,
    behavioral_analysis: pd.DataFrame,
    product_preference_analysis: pd.DataFrame,
    segment_identity: pd.DataFrame,
    recommendations: pd.DataFrame,
    targeting_summary: pd.DataFrame,
    crosstabs: dict,
) -> None:
    print_section("SECTION 11: CREATE CUSTOMER TARGETING DASHBOARD")

    print_purpose_objective(
        purpose="Create an interactive customer targeting dashboard.",
        objective="Tell a structured business story from segment identity to value, resource allocation, composition, and action.",
    )

    total_customers = int(targeting_summary["Customers"].sum())
    total_segments = int(targeting_summary["Final_Segment"].nunique())
    high_priority_segments = int((targeting_summary["Priority_Level"] == "High").sum())

    top_value_row = targeting_summary.sort_values("Business_Score", ascending=False).iloc[0]
    top_value_segment = top_value_row["Business_Segment_Name"]

    fig_segment_size = px.bar(
        targeting_summary.sort_values("Customers", ascending=False),
        x="Business_Segment_Name",
        y="Customers",
        text="Customers",
        title="Segment Size Distribution",
        labels={"Business_Segment_Name": "Customer Segment", "Customers": "Customers"},
    )
    fig_segment_size.update_layout(
        xaxis_tickangle=-20,
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )
    fig_segment_size.write_html(SEGMENT_SIZE_CHART_FILE)

    fig_value_profit = go.Figure()

    if "Total_Customer_Value_USD" in recommendations.columns:
        fig_value_profit.add_trace(
            go.Bar(
                x=recommendations["Business_Segment_Name"],
                y=recommendations["Total_Customer_Value_USD"],
                name="Avg Customer Value",
                text=[f"${x:,.0f}" for x in recommendations["Total_Customer_Value_USD"]],
                textposition="outside",
            )
        )

    if "Total_Customer_Profit_USD" in recommendations.columns:
        fig_value_profit.add_trace(
            go.Bar(
                x=recommendations["Business_Segment_Name"],
                y=recommendations["Total_Customer_Profit_USD"],
                name="Avg Customer Profit",
                text=[f"${x:,.0f}" for x in recommendations["Total_Customer_Profit_USD"]],
                textposition="outside",
            )
        )

    fig_value_profit.update_layout(
        title="Average Customer Value and Profit by Segment",
        xaxis_title="Customer Segment",
        yaxis_title="USD",
        barmode="group",
        legend=dict(
            orientation="h",
            y=2,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        xaxis_tickangle=-20,
        margin=dict(t=90),
    )
    fig_value_profit.write_html(SEGMENT_VALUE_PROFIT_FILE)

    allocation_mix = (
        targeting_summary.groupby("Marketing_Resource_Allocation")
        .agg(Segments=("Final_Segment", "count"), Customers=("Customers", "sum"))
        .reset_index()
    )

    fig_allocation = px.pie(
        allocation_mix,
        names="Marketing_Resource_Allocation",
        values="Customers",
        title="Marketing Resource Allocation by Customer Coverage",
        hole=0.45,
    )
    fig_allocation.write_html(SEGMENT_RESOURCE_ALLOCATION_FILE)

    score_cols = [
        "Value_Score",
        "Profit_Score",
        "Loyalty_Score",
        "Engagement_Score",
        "Satisfaction_Scorecard",
        "Risk_Score",
        "Premium_Preference_Score",
        "Business_Score",
    ]

    available_score_cols = [col for col in score_cols if col in segment_identity.columns]

    fig_identity = px.imshow(
        segment_identity.set_index("Business_Segment_Name")[available_score_cols],
        title="Segment Identity Scorecard",
        labels=dict(color="Score"),
        aspect="auto",
    )
    fig_identity.write_html(SEGMENT_IDENTITY_SCORECARD_FILE)

    heatmap_html = "<p>No crosstab table was available for heatmap visualization.</p>"

    if len(crosstabs) > 0:
        first_name = list(crosstabs.keys())[0]
        first = crosstabs[first_name].copy()
        heatmap_df = first.set_index("Business_Segment_Name")
        heatmap_df = heatmap_df.apply(pd.to_numeric, errors="coerce").fillna(0)

        fig_cross = px.imshow(
            heatmap_df,
            title=f"Customer Composition Heatmap: {first_name.replace('_', ' ').title()}",
            labels=dict(color="Segment Share (%)"),
            aspect="auto",
        )
        fig_cross.write_html(SEGMENT_CROSSTAB_HEATMAP_FILE)
        heatmap_html = fig_cross.to_html(full_html=False, include_plotlyjs=False)

    identity_html = dataframe_to_html_table(segment_identity, 10)
    summary_html = dataframe_to_html_table(targeting_summary, 10)
    recommendation_html = dataframe_to_html_table(recommendations, 10)
    demographic_html = dataframe_to_html_table(demographic_analysis, 10)
    behavioral_html = dataframe_to_html_table(behavioral_analysis, 10)
    product_html = dataframe_to_html_table(product_preference_analysis, 10)

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Ecommerce Customer Targeting Dashboard</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                background-color: #f4f6f8;
                color: #1f2937;
            }}
            .container {{
                width: 92%;
                margin: auto;
                padding: 30px 0;
            }}
            .hero {{
                background: linear-gradient(135deg, #0f172a, #334155);
                color: white;
                padding: 36px;
                border-radius: 16px;
                margin-bottom: 28px;
            }}
            .hero h1 {{
                margin-top: 0;
                font-size: 34px;
            }}
            .hero p {{
                font-size: 16px;
                line-height: 1.6;
                max-width: 1000px;
            }}
            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 18px;
                margin-bottom: 28px;
            }}
            .kpi-card {{
                background: white;
                padding: 22px;
                border-radius: 14px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            }}
            .kpi-label {{
                font-size: 13px;
                color: #6b7280;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }}
            .kpi-value {{
                font-size: 26px;
                font-weight: bold;
                margin-top: 10px;
                color: #111827;
            }}
            .section {{
                background: white;
                padding: 28px;
                margin-bottom: 28px;
                border-radius: 14px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            }}
            .section h2 {{
                margin-top: 0;
                color: #111827;
            }}
            .section p {{
                line-height: 1.65;
                color: #374151;
            }}
            .story-box {{
                background: #eef2ff;
                padding: 18px;
                border-left: 5px solid #4f46e5;
                border-radius: 8px;
                margin-bottom: 20px;
            }}
            .success-box {{
                background: #ecfdf5;
                padding: 18px;
                border-left: 5px solid #10b981;
                border-radius: 8px;
                margin-bottom: 20px;
            }}
            .warning-box {{
                background: #fff7ed;
                padding: 18px;
                border-left: 5px solid #f97316;
                border-radius: 8px;
                margin-bottom: 20px;
            }}
            .table-wrapper {{
                overflow-x: auto;
                margin-top: 18px;
            }}
            table.data-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 13px;
                min-width: 1200px;
            }}
            table.data-table th {{
                background: #111827;
                color: white;
                padding: 10px;
                text-align: center;
            }}
            table.data-table td {{
                border: 1px solid #e5e7eb;
                padding: 9px;
                text-align: center;
            }}
            table.data-table tr:nth-child(even) {{
                background: #f9fafb;
            }}
            .footer {{
                text-align: center;
                color: #6b7280;
                margin-top: 30px;
                font-size: 13px;
            }}
            @media (max-width: 1000px) {{
                .kpi-grid {{
                    grid-template-columns: repeat(2, 1fr);
                }}
            }}
            @media (max-width: 600px) {{
                .kpi-grid {{
                    grid-template-columns: 1fr;
                }}
            }}
        </style>
    </head>

    <body>
        <div class="container">

            <div class="hero">
                <h1>Ecommerce Customer Targeting Dashboard</h1>
                <p>
                    This dashboard converts customer segments into business-ready targeting strategies.
                    It moves from customer coverage to value, segment identity, marketing resource allocation,
                    customer composition, and final recommended actions.
                </p>
            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Total Customers</div>
                    <div class="kpi-value">{total_customers:,}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Final Segments</div>
                    <div class="kpi-value">{total_segments}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">High Priority Segments</div>
                    <div class="kpi-value">{high_priority_segments}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Top Business Segment</div>
                    <div class="kpi-value">{top_value_segment}</div>
                </div>
            </div>

            <div class="section">
                <h2>1. Targeting Objective</h2>
                <div class="story-box">
                    <strong>Purpose:</strong> Turn statistical clusters into actionable marketing segments.
                    <br><br>
                    <strong>Logic:</strong> The workflow names each segment using a business scorecard,
                    evaluates customer value and profitability, defines resource allocation priorities,
                    and produces targeting actions for marketing execution.
                </div>
            </div>

            <div class="section">
                <h2>2. Segment Size and Coverage</h2>
                <p>
                    This section shows how customers are distributed across the final business segments.
                    Segment size helps determine campaign scale and operational reach.
                </p>
                {fig_segment_size.to_html(full_html=False, include_plotlyjs="cdn")}
            </div>

            <div class="section">
                <h2>3. Customer Value and Profitability</h2>
                <p>
                    This section compares average customer value and profit by segment.
                    The legend is placed above the chart to keep the customer segment labels readable.
                </p>
                {fig_value_profit.to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>4. Segment Identity Scorecard</h2>
                <p>
                    Segment names are based on multiple business dimensions, not simple one-variable rules.
                    Scores range from 0 to 100 and summarize value, profit, loyalty, engagement,
                    satisfaction, risk, and premium preference.
                </p>
                <div class="table-wrapper">
                    {identity_html}
                </div>
                {fig_identity.to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>5. Marketing Resource Allocation</h2>
                <p>
                    This replaces the vague idea of a “priority mix.” It explains how marketing investment
                    should be allocated across segments based on customer value, profit, risk, and business score.
                </p>
                <div class="warning-box">
                    <strong>Interpretation:</strong>
                    Immediate Investment = segments that require strong marketing attention.
                    Growth Investment = segments with expansion potential.
                    Maintenance / Low-Cost Automation = segments best served with efficient automated campaigns.
                </div>
                {fig_allocation.to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>6. Customer Composition Crosstab</h2>
                <p>
                    Crosstab analysis shows which demographic or behavioral groups are concentrated inside
                    each customer segment.
                </p>
                {heatmap_html}
            </div>

            <div class="section">
                <h2>7. Customer Targeting Summary</h2>
                <div class="table-wrapper">
                    {summary_html}
                </div>
            </div>

            <div class="section">
                <h2>8. Marketing Targeting Recommendations</h2>
                <div class="table-wrapper">
                    {recommendation_html}
                </div>
            </div>

            <div class="section">
                <h2>9. Demographic Profile</h2>
                <div class="table-wrapper">
                    {demographic_html}
                </div>
            </div>

            <div class="section">
                <h2>10. Behavioral Profile</h2>
                <div class="table-wrapper">
                    {behavioral_html}
                </div>
            </div>

            <div class="section">
                <h2>11. Product Preference Profile</h2>
                <div class="table-wrapper">
                    {product_html}
                </div>
            </div>

            <div class="section">
                <h2>12. Final Targeting Recommendation</h2>
                <div class="success-box">
                    Prioritize segments classified as <strong>Immediate Investment</strong> for personalized
                    retention, upsell, and loyalty programs. Use <strong>Growth Investment</strong> segments
                    for cross-sell and conversion campaigns, and manage lower-priority segments through
                    efficient automated marketing.
                </div>
            </div>

            <div class="footer">
                Generated by src/04_customer_targeting.py
            </div>

        </div>
    </body>
    </html>
    """

    CUSTOMER_TARGETING_DASHBOARD_FILE.write_text(html_content, encoding="utf-8")

    print()
    print_metric("Segment Size Chart", project_path(SEGMENT_SIZE_CHART_FILE))
    print_metric("Value Profit Chart", project_path(SEGMENT_VALUE_PROFIT_FILE))
    print_metric("Marketing Resource Allocation", project_path(SEGMENT_RESOURCE_ALLOCATION_FILE))
    print_metric("Segment Identity Scorecard", project_path(SEGMENT_IDENTITY_SCORECARD_FILE))
    print_metric("Crosstab Heatmap", project_path(SEGMENT_CROSSTAB_HEATMAP_FILE))
    print_metric("Customer Targeting Dashboard", project_path(CUSTOMER_TARGETING_DASHBOARD_FILE))

    section_completed(11, "Save Customer Targeting Outputs")


# =============================================================================
# SECTION 12: SAVE CUSTOMER TARGETING OUTPUTS
# =============================================================================

def save_outputs(
    final_segments: pd.DataFrame,
    demographic_analysis: pd.DataFrame,
    behavioral_analysis: pd.DataFrame,
    product_preference_analysis: pd.DataFrame,
    segment_identity: pd.DataFrame,
    recommendations: pd.DataFrame,
    targeting_summary: pd.DataFrame,
    crosstabs: dict,
) -> None:
    print_section("SECTION 12: SAVE CUSTOMER TARGETING OUTPUTS")

    print_purpose_objective(
        purpose="Save all customer targeting datasets.",
        objective="Create reusable outputs for visualization, executive dashboarding, and marketing decision-making.",
    )

    final_segments.to_csv(FINAL_SEGMENTS_FILE, index=False)
    round_numeric_columns(demographic_analysis).to_csv(DEMOGRAPHIC_ANALYSIS_FILE, index=False)
    round_numeric_columns(behavioral_analysis).to_csv(BEHAVIORAL_ANALYSIS_FILE, index=False)
    round_numeric_columns(product_preference_analysis).to_csv(PRODUCT_PREFERENCE_ANALYSIS_FILE, index=False)
    round_numeric_columns(segment_identity).to_csv(SEGMENT_IDENTITY_MATRIX_FILE, index=False)
    round_numeric_columns(recommendations).to_csv(MARKETING_RECOMMENDATIONS_FILE, index=False)
    round_numeric_columns(targeting_summary).to_csv(CUSTOMER_TARGETING_SUMMARY_FILE, index=False)

    crosstab_output_files = []

    for name, table in crosstabs.items():
        output_file = TARGETING_DIR / f"{name}.csv"
        table.to_csv(output_file, index=False)
        crosstab_output_files.append(output_file)

    print()
    print_metric("Final Customer Segments", project_path(FINAL_SEGMENTS_FILE))
    print_metric("Segment Identity Matrix", project_path(SEGMENT_IDENTITY_MATRIX_FILE))
    print_metric("Demographic Analysis", project_path(DEMOGRAPHIC_ANALYSIS_FILE))
    print_metric("Behavioral Analysis", project_path(BEHAVIORAL_ANALYSIS_FILE))
    print_metric("Product Preference Analysis", project_path(PRODUCT_PREFERENCE_ANALYSIS_FILE))
    print_metric("Marketing Recommendations", project_path(MARKETING_RECOMMENDATIONS_FILE))
    print_metric("Customer Targeting Summary", project_path(CUSTOMER_TARGETING_SUMMARY_FILE))

    for output_file in crosstab_output_files:
        print_metric("Crosstab Output", project_path(output_file))

    section_completed(12, "Executive Dashboard")


# =============================================================================
# SECTION 13: MAIN EXECUTION
# =============================================================================

def main() -> None:
    print_section("CUSTOMER TARGETING ANALYSIS STARTED")

    print_purpose_objective(
        purpose="Convert customer segments into actionable marketing targeting outputs.",
        objective="Profile each segment and create recommendations for retention, conversion, loyalty, and growth.",
    )

    print_metric("Workflow", "Customer Targeting Started")

    final_segments, segment_profiles, model_comparison = load_clustering_outputs()

    final_segments, segment_identity = create_segment_identity_matrix(final_segments)

    demographic_analysis = create_demographic_analysis(final_segments)
    behavioral_analysis = create_behavioral_analysis(final_segments)
    product_preference_analysis = create_product_preference_analysis(final_segments)
    crosstabs = create_crosstab_analysis(final_segments)

    recommendations = create_marketing_recommendations(
        demographic_analysis=demographic_analysis,
        behavioral_analysis=behavioral_analysis,
        segment_identity=segment_identity,
    )

    targeting_summary = create_customer_targeting_summary(recommendations)

    create_customer_targeting_dashboard(
        demographic_analysis=demographic_analysis,
        behavioral_analysis=behavioral_analysis,
        product_preference_analysis=product_preference_analysis,
        segment_identity=segment_identity,
        recommendations=recommendations,
        targeting_summary=targeting_summary,
        crosstabs=crosstabs,
    )

    save_outputs(
        final_segments=final_segments,
        demographic_analysis=demographic_analysis,
        behavioral_analysis=behavioral_analysis,
        product_preference_analysis=product_preference_analysis,
        segment_identity=segment_identity,
        recommendations=recommendations,
        targeting_summary=targeting_summary,
        crosstabs=crosstabs,
    )

    print_section("PROCESS COMPLETED")
    print("Customer targeting analysis completed successfully.")
    print()
    print_metric("Status", "SUCCESS")
    print_metric("Final Customer Segments", project_path(FINAL_SEGMENTS_FILE))
    print_metric("Customer Targeting Summary", project_path(CUSTOMER_TARGETING_SUMMARY_FILE))
    print_metric("Customer Targeting Dashboard", project_path(CUSTOMER_TARGETING_DASHBOARD_FILE))
    print_metric("Next Script", "python src/05_executive_dashboard.py")


if __name__ == "__main__":
    main()