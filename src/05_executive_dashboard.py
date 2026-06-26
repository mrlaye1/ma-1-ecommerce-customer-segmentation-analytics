# =============================================================================
# Project : 1- ecommerce-customer-segmentation-analytics
# File    : 05_executive_dashboard.py
# Purpose : Build final executive dashboard for customer segmentation analytics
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
DIAGNOSTICS_DIR = RESULTS_DIR / "diagnostics"

FIGURES_DIR = PROJECT_ROOT / "figures"
EXECUTIVE_FIGURES_DIR = FIGURES_DIR / "executive"

EXECUTIVE_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FINAL_SEGMENTS_FILE = CLUSTERING_DIR / "final_customer_segments.csv"
FINAL_SEGMENT_PROFILES_FILE = CLUSTERING_DIR / "final_segment_profiles.csv"
MODEL_COMPARISON_FILE = CLUSTERING_DIR / "clustering_model_comparison.csv"

TARGETING_SUMMARY_FILE = TARGETING_DIR / "customer_targeting_summary.csv"
SEGMENT_IDENTITY_FILE = TARGETING_DIR / "segment_identity_matrix.csv"
MARKETING_RECOMMENDATIONS_FILE = TARGETING_DIR / "marketing_recommendations.csv"
DEMOGRAPHIC_ANALYSIS_FILE = TARGETING_DIR / "demographic_analysis.csv"
BEHAVIORAL_ANALYSIS_FILE = TARGETING_DIR / "behavioral_analysis.csv"
PRODUCT_PREFERENCE_ANALYSIS_FILE = TARGETING_DIR / "product_preference_analysis.csv"

CLUSTER_SCORECARD_FILE = DIAGNOSTICS_DIR / "cluster_selection_scorecard.csv"

EXECUTIVE_DASHBOARD_FILE = EXECUTIVE_FIGURES_DIR / "executive_dashboard.html"
EXECUTIVE_SUMMARY_FILE = RESULTS_DIR / "executive_summary.csv"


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


def dataframe_to_html_table(df: pd.DataFrame, max_rows: int = 10) -> str:
    return (
        round_numeric_columns(df.head(max_rows), 3)
        .to_html(index=False, classes="data-table")
    )


def safe_sum(df: pd.DataFrame, col: str) -> float:
    return float(df[col].sum()) if col in df.columns else 0.0


def safe_mean(df: pd.DataFrame, col: str) -> float:
    return float(df[col].mean()) if col in df.columns else 0.0


# =============================================================================
# SECTION 3: LOAD EXECUTIVE INPUTS
# =============================================================================

def load_inputs() -> dict:
    print_section("SECTION 3: LOAD EXECUTIVE INPUTS")

    print_purpose_objective(
        purpose="Load all outputs produced by diagnostics, clustering, and targeting scripts.",
        objective="Use validated pipeline outputs to create one executive-level customer segmentation dashboard.",
    )

    required_files = [
        FINAL_SEGMENTS_FILE,
        FINAL_SEGMENT_PROFILES_FILE,
        MODEL_COMPARISON_FILE,
        TARGETING_SUMMARY_FILE,
        SEGMENT_IDENTITY_FILE,
        MARKETING_RECOMMENDATIONS_FILE,
        DEMOGRAPHIC_ANALYSIS_FILE,
        BEHAVIORAL_ANALYSIS_FILE,
        PRODUCT_PREFERENCE_ANALYSIS_FILE,
        CLUSTER_SCORECARD_FILE,
    ]

    print_step("Checking required input files...")

    for file in required_files:
        validate_file(file)

    print_step("Loading final customer segments...")
    final_segments = pd.read_csv(FINAL_SEGMENTS_FILE)

    print_step("Loading segment profiles...")
    final_profiles = pd.read_csv(FINAL_SEGMENT_PROFILES_FILE)

    print_step("Loading model comparison results...")
    model_comparison = pd.read_csv(MODEL_COMPARISON_FILE)

    print_step("Loading customer targeting summary...")
    targeting_summary = pd.read_csv(TARGETING_SUMMARY_FILE)

    print_step("Loading segment identity matrix...")
    segment_identity = pd.read_csv(SEGMENT_IDENTITY_FILE)

    print_step("Loading marketing recommendations...")
    marketing_recommendations = pd.read_csv(MARKETING_RECOMMENDATIONS_FILE)

    print_step("Loading demographic, behavioral, and product preference analysis...")
    demographic_analysis = pd.read_csv(DEMOGRAPHIC_ANALYSIS_FILE)
    behavioral_analysis = pd.read_csv(BEHAVIORAL_ANALYSIS_FILE)
    product_preference_analysis = pd.read_csv(PRODUCT_PREFERENCE_ANALYSIS_FILE)

    print_step("Loading diagnostic cluster scorecard...")
    cluster_scorecard = pd.read_csv(CLUSTER_SCORECARD_FILE)

    print()
    print_metric("Final Customer Records", f"{len(final_segments):,}")
    print_metric("Final Segments", f"{final_segments['Final_Segment'].nunique():,}")
    print_metric("Targeting Summary", project_path(TARGETING_SUMMARY_FILE))
    print_metric("Segment Identity Matrix", project_path(SEGMENT_IDENTITY_FILE))

    section_completed(3, "Create Executive Summary")

    return {
        "final_segments": final_segments,
        "final_profiles": final_profiles,
        "model_comparison": model_comparison,
        "targeting_summary": targeting_summary,
        "segment_identity": segment_identity,
        "marketing_recommendations": marketing_recommendations,
        "demographic_analysis": demographic_analysis,
        "behavioral_analysis": behavioral_analysis,
        "product_preference_analysis": product_preference_analysis,
        "cluster_scorecard": cluster_scorecard,
    }


# =============================================================================
# SECTION 4: CREATE EXECUTIVE SUMMARY
# =============================================================================

def create_executive_summary(data: dict) -> pd.DataFrame:
    print_section("SECTION 4: CREATE EXECUTIVE SUMMARY")

    print_purpose_objective(
        purpose="Create a concise executive summary of the segmentation project.",
        objective="Summarize customer base size, selected model, segment count, value, profit, and targeting priorities.",
    )

    final_segments = data["final_segments"]
    model_comparison = data["model_comparison"]
    targeting_summary = data["targeting_summary"]
    cluster_scorecard = data["cluster_scorecard"]

    best_model_row = model_comparison.sort_values(
        ["Overall_Rank", "Model_Decision_Score"]
    ).iloc[0]

    recommended_k = int(cluster_scorecard.sort_values(
        ["Final_Rank", "Decision_Score"]
    ).iloc[0]["Number_of_Clusters"])

    total_customers = len(final_segments)
    final_segments_count = final_segments["Final_Segment"].nunique()

    total_value = safe_sum(final_segments, "Total_Customer_Value_USD")
    total_profit = safe_sum(final_segments, "Total_Customer_Profit_USD")
    avg_value = safe_mean(final_segments, "Total_Customer_Value_USD")
    avg_profit = safe_mean(final_segments, "Total_Customer_Profit_USD")

    high_priority_segments = (
        targeting_summary["Priority_Level"].eq("High").sum()
        if "Priority_Level" in targeting_summary.columns
        else 0
    )

    immediate_investment_customers = 0

    if "Marketing_Resource_Allocation" in targeting_summary.columns:
        immediate_investment_customers = targeting_summary.loc[
            targeting_summary["Marketing_Resource_Allocation"] == "Immediate Investment",
            "Customers",
        ].sum()

    summary = pd.DataFrame(
        [
            {"Metric": "Total Customers", "Value": total_customers},
            {"Metric": "Recommended Cluster Count", "Value": f"k={recommended_k}"},
            {"Metric": "Final Segment Count", "Value": final_segments_count},
            {"Metric": "Selected Model", "Value": best_model_row["Model"]},
            {"Metric": "Selected Model k", "Value": f"k={int(best_model_row['Number_of_Clusters'])}"},
            {"Metric": "Total Customer Value USD", "Value": round(total_value, 3)},
            {"Metric": "Total Customer Profit USD", "Value": round(total_profit, 3)},
            {"Metric": "Average Customer Value USD", "Value": round(avg_value, 3)},
            {"Metric": "Average Customer Profit USD", "Value": round(avg_profit, 3)},
            {"Metric": "High Priority Segments", "Value": int(high_priority_segments)},
            {"Metric": "Immediate Investment Customers", "Value": int(immediate_investment_customers)},
        ]
    )

    summary.to_csv(EXECUTIVE_SUMMARY_FILE, index=False)

    print()
    print_metric("Executive Summary", project_path(EXECUTIVE_SUMMARY_FILE))
    print_metric("Selected Model", best_model_row["Model"])
    print_metric("Selected k", f"k={int(best_model_row['Number_of_Clusters'])}")
    print_metric("Total Customers", f"{total_customers:,}")
    print_metric("Final Segments", f"{final_segments_count:,}")

    section_completed(4, "Create Executive Visuals")

    return summary


# =============================================================================
# SECTION 5: CREATE EXECUTIVE VISUALS
# =============================================================================

def create_visuals(data: dict) -> dict:
    print_section("SECTION 5: CREATE EXECUTIVE VISUALS")

    print_purpose_objective(
        purpose="Create and save executive visuals that summarize the customer segmentation story.",
        objective="Generate standalone HTML charts for segment coverage, value, resource allocation, model selection, and segment identity.",
    )

    targeting_summary = data["targeting_summary"]
    segment_identity = data["segment_identity"]
    model_comparison = data["model_comparison"]

    segment_size_file = EXECUTIVE_FIGURES_DIR / "executive_segment_coverage.html"
    value_profit_file = EXECUTIVE_FIGURES_DIR / "executive_value_profit.html"
    allocation_file = EXECUTIVE_FIGURES_DIR / "executive_resource_allocation.html"
    identity_file = EXECUTIVE_FIGURES_DIR / "executive_segment_identity_scorecard.html"
    model_file = EXECUTIVE_FIGURES_DIR / "executive_model_comparison.html"

    print_step("Creating and saving segment size chart...")

    fig_segment_size = px.bar(
        targeting_summary.sort_values("Customers", ascending=False),
        x="Business_Segment_Name",
        y="Customers",
        text="Customers",
        title="Customer Coverage by Segment",
        labels={"Business_Segment_Name": "Segment", "Customers": "Customers"},
    )

    fig_segment_size.update_traces(texttemplate="%{text:,.0f}", textposition="outside")

    fig_segment_size.update_layout(
        xaxis_tickangle=-20,
        legend=dict(orientation="h", y=2, x=0.5, xanchor="center"),
        margin=dict(t=90),
    )

    fig_segment_size.write_html(segment_size_file)

    print_step("Creating and saving segment value and profit chart...")

    fig_value_profit = go.Figure()

    if "Total_Customer_Value_USD" in targeting_summary.columns:
        fig_value_profit.add_trace(
            go.Bar(
                x=targeting_summary["Business_Segment_Name"],
                y=targeting_summary["Total_Customer_Value_USD"],
                name="Average Customer Value",
                text=[f"${x:,.0f}" for x in targeting_summary["Total_Customer_Value_USD"]],
                textposition="outside",
            )
        )

    if "Total_Customer_Profit_USD" in targeting_summary.columns:
        fig_value_profit.add_trace(
            go.Bar(
                x=targeting_summary["Business_Segment_Name"],
                y=targeting_summary["Total_Customer_Profit_USD"],
                name="Average Customer Profit",
                text=[f"${x:,.0f}" for x in targeting_summary["Total_Customer_Profit_USD"]],
                textposition="outside",
            )
        )

    fig_value_profit.update_layout(
        title="Average Customer Value and Profit by Segment",
        xaxis_title="Segment",
        yaxis_title="USD",
        barmode="group",
        legend=dict(
            orientation="h",
            y=2,
            x=0.5,
            xanchor="left",
            yanchor="bottom",
        ),
        xaxis_tickangle=-20,
        margin=dict(t=90),
    )

    fig_value_profit.write_html(value_profit_file)

    print_step("Creating and saving marketing resource allocation chart...")

    if "Marketing_Resource_Allocation" in targeting_summary.columns:
        allocation = (
            targeting_summary.groupby("Marketing_Resource_Allocation")
            .agg(Customers=("Customers", "sum"))
            .reset_index()
        )
    else:
        allocation = pd.DataFrame(
            {
                "Marketing_Resource_Allocation": ["Unclassified"],
                "Customers": [targeting_summary["Customers"].sum()],
            }
        )

    fig_allocation = px.pie(
        allocation,
        names="Marketing_Resource_Allocation",
        values="Customers",
        title="Marketing Resource Allocation by Customer Coverage",
        hole=0.45,
    )

    fig_allocation.update_layout(
        legend=dict(
            orientation="h",
            y=-0.05,
            x=0.5,
            xanchor="center",
        )
    )

    fig_allocation.write_html(allocation_file)

    print_step("Creating and saving segment identity scorecard heatmap...")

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

    available_score_cols = [
        col for col in score_cols if col in segment_identity.columns
    ]

    fig_identity = px.imshow(
        segment_identity.set_index("Business_Segment_Name")[available_score_cols],
        title="Segment Identity Scorecard",
        labels=dict(color="Score"),
        aspect="auto",
    )

    fig_identity.write_html(identity_file)

    print_step("Creating and saving model comparison chart...")

    model_plot = model_comparison.copy()
    model_plot["Model_k"] = (
        model_plot["Model"].astype(str)
        + " k="
        + model_plot["Number_of_Clusters"].astype(int).astype(str)
    )

    fig_model = px.bar(
        model_plot.sort_values("Model_Decision_Score"),
        x="Model_k",
        y="Model_Decision_Score",
        color="Model",
        title="Clustering Model Decision Score Comparison",
        labels={"Model_Decision_Score": "Decision Score"},
    )

    fig_model.update_layout(
        xaxis_tickangle=-20,
        legend=dict(
            orientation="h",
            y=1.15,
            x=0.5,
            xanchor="center",
        ),
        margin=dict(t=90),
    )

    fig_model.write_html(model_file)

    print()
    print_metric("Segment Coverage Chart", project_path(segment_size_file))
    print_metric("Value Profit Chart", project_path(value_profit_file))
    print_metric("Resource Allocation Chart", project_path(allocation_file))
    print_metric("Segment Identity Scorecard", project_path(identity_file))
    print_metric("Model Comparison Chart", project_path(model_file))

    figures = {
        "segment_size": fig_segment_size,
        "value_profit": fig_value_profit,
        "allocation": fig_allocation,
        "identity": fig_identity,
        "model": fig_model,
    }

    section_completed(5, "Build Executive Dashboard")

    return figures


# =============================================================================
# SECTION 6: BUILD EXECUTIVE DASHBOARD
# =============================================================================

def build_dashboard(data: dict, summary: pd.DataFrame, figures: dict) -> None:
    print_section("SECTION 6: BUILD EXECUTIVE DASHBOARD")

    print_purpose_objective(
        purpose="Build a single executive HTML dashboard.",
        objective="Tell the full business story from diagnostics and model selection to segment identity, value, and targeting actions.",
    )

    final_segments = data["final_segments"]
    targeting_summary = data["targeting_summary"]
    segment_identity = data["segment_identity"]
    marketing_recommendations = data["marketing_recommendations"]
    model_comparison = data["model_comparison"]
    cluster_scorecard = data["cluster_scorecard"]

    best_model_row = model_comparison.sort_values(
        ["Overall_Rank", "Model_Decision_Score"]
    ).iloc[0]

    best_cluster_row = cluster_scorecard.sort_values(
        ["Final_Rank", "Decision_Score"]
    ).iloc[0]

    total_customers = len(final_segments)
    final_segments_count = final_segments["Final_Segment"].nunique()
    selected_model = best_model_row["Model"]
    selected_k = int(best_model_row["Number_of_Clusters"])
    recommended_k = int(best_cluster_row["Number_of_Clusters"])

    total_value = safe_sum(final_segments, "Total_Customer_Value_USD")
    total_profit = safe_sum(final_segments, "Total_Customer_Profit_USD")

    high_priority_segments = (
        targeting_summary["Priority_Level"].eq("High").sum()
        if "Priority_Level" in targeting_summary.columns
        else 0
    )

    top_segment = (
        segment_identity.sort_values("Business_Score", ascending=False)
        .iloc[0]["Business_Segment_Name"]
        if "Business_Score" in segment_identity.columns
        else targeting_summary.iloc[0]["Business_Segment_Name"]
    )


    at_risk_segment = (
        segment_identity.loc[
            segment_identity["Retention_Risk_Level"] == "High",
            "Business_Segment_Name"
        ].iloc[0]
        if "Retention_Risk_Level" in segment_identity.columns
        and (segment_identity["Retention_Risk_Level"] == "High").any()
        else "None"
    )


    summary_html = dataframe_to_html_table(summary, max_rows=20)
    targeting_summary_html = dataframe_to_html_table(targeting_summary, max_rows=10)
    identity_html = dataframe_to_html_table(segment_identity, max_rows=10)
    recommendations_html = dataframe_to_html_table(marketing_recommendations, max_rows=10)
    model_html = dataframe_to_html_table(model_comparison, max_rows=10)
    cluster_scorecard_html = dataframe_to_html_table(cluster_scorecard, max_rows=10)

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Ecommerce Customer Segmentation Executive Dashboard</title>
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
                background: linear-gradient(135deg, #020617, #1e293b);
                color: white;
                padding: 38px;
                border-radius: 18px;
                margin-bottom: 28px;
            }}

            .hero h1 {{
                margin-top: 0;
                font-size: 36px;
            }}

            .hero p {{
                font-size: 16px;
                line-height: 1.65;
                max-width: 1050px;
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
                font-size: 28px;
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
                <h1>Ecommerce Customer Segmentation Executive Dashboard</h1>
                <p>
                    This dashboard consolidates the full customer segmentation workflow into one executive view.
                    It summarizes clustering diagnostics, model selection, customer segment identities, segment value,
                    marketing resource allocation, and recommended customer targeting actions.
                </p>
            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Total Customers</div>
                    <div class="kpi-value">{total_customers:,}</div>
                </div>


                <div class="kpi-card">
                    <div class="kpi-label">Best Model</div>
                    <div class="kpi-value">{selected_model}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Model Selected Clusters</div>
                    <div class="kpi-value">k={selected_k}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Final Clusters Count</div>
                    <div class="kpi-value">{final_segments_count}</div>
                </div>

            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Top Segment</div>
                    <div class="kpi-value">{top_segment}</div>
                </div>
                

                <div class="kpi-card">
                    <div class="kpi-label">Highest Risk Segment</div>
                    <div class="kpi-value">{at_risk_segment}</div>
                </div>


                <div class="kpi-card">
                    <div class="kpi-label">Total Customer Value</div>
                    <div class="kpi-value">${total_value:,.0f}</div>
                </div>


                <div class="kpi-card">
                    <div class="kpi-label">Total Customer Profit</div>
                    <div class="kpi-value">${total_profit:,.0f}</div>
                </div>


            </div>

            <div class="section">
                <h2>1. Executive Objective</h2>
                <div class="story-box">
                    <strong>Purpose:</strong> Translate customer segmentation analytics into a business-ready
                    executive decision tool.
                    <br><br>
                    <strong>Logic:</strong> The project first determines the right number of segments, then compares
                    clustering algorithms, profiles the resulting segments, and finally converts those profiles into
                    targeting strategies.
                </div>
            </div>

            <div class="section">
                <h2>2. Cluster Selection and Model Decision</h2>
                <p>
                    The diagnostics scorecard identifies the recommended number of customer segments.
                    The model comparison then evaluates clustering algorithms and selects the final model.
                </p>
                <div class="table-wrapper">
                    {cluster_scorecard_html}
                </div>
                <br>
                {figures["model"].to_html(full_html=False, include_plotlyjs="cdn")}
                <div class="table-wrapper">
                    {model_html}
                </div>
            </div>

            <div class="section">
                <h2>3. Customer Segment Coverage</h2>
                <p>
                    This section shows how the customer base is distributed across the final business segments.
                    Segment size helps executives understand campaign reach and operational scale.
                </p>
                {figures["segment_size"].to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>4. Segment Value and Profitability</h2>
                <p>
                    This chart compares average customer value and profit by segment. It helps identify which
                    segments deserve higher-touch retention, loyalty, and upsell campaigns.
                </p>
                {figures["value_profit"].to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>5. Segment Identity Scorecard</h2>
                <p>
                    Each segment name is supported by a multi-dimensional scorecard covering value, profit,
                    loyalty, engagement, satisfaction, risk, and premium preference.
                </p>
                {figures["identity"].to_html(full_html=False, include_plotlyjs=False)}
                <div class="table-wrapper">
                    {identity_html}
                </div>
            </div>

            <div class="section">
                <h2>6. Marketing Resource Allocation</h2>
                <p>
                    This replaces the vague idea of a priority mix. It shows where marketing investment should
                    be concentrated based on customer coverage and segment priority.
                </p>
                <div class="warning-box">
                    <strong>Interpretation:</strong>
                    Immediate Investment segments receive the strongest campaign focus.
                    Growth Investment segments are targeted for upsell, conversion, and engagement.
                    Maintenance segments are managed through efficient automation.
                </div>
                {figures["allocation"].to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>7. Customer Targeting Summary</h2>
                <p>
                    This table summarizes each segment, priority level, resource allocation recommendation,
                    business score, and recommended strategy.
                </p>
                <div class="table-wrapper">
                    {targeting_summary_html}
                </div>
            </div>

            <div class="section">
                <h2>8. Marketing Recommendations</h2>
                <p>
                    These recommendations convert segment insights into concrete actions for marketing execution.
                </p>
                <div class="table-wrapper">
                    {recommendations_html}
                </div>
            </div>

            <div class="section">
                <h2>9. Executive Summary Table</h2>
                <p>
                    This table provides a compact summary of the project outputs and key executive metrics.
                </p>
                <div class="table-wrapper">
                    {summary_html}
                </div>
            </div>

            <div class="section">
                <h2>10. Final Executive Recommendation</h2>
                <div class="success-box">
                    The final customer segmentation solution identifies <strong>{final_segments_count}</strong>
                    actionable customer segments using <strong>{selected_model}</strong> with <strong>k={selected_k}</strong>.
                    Marketing teams should prioritize high-value and immediate-investment segments for personalized
                    retention, loyalty, and upsell programs, while using efficient automation for lower-priority groups.
                </div>
            </div>

            <div class="footer">
                Generated by src/05_executive_dashboard.py
            </div>

        </div>
    </body>
    </html>
    """

    EXECUTIVE_DASHBOARD_FILE.write_text(html_content, encoding="utf-8")

    print()
    print_metric("Executive Dashboard", project_path(EXECUTIVE_DASHBOARD_FILE))

    section_completed(6, "Process Completed")


# =============================================================================
# SECTION 7: MAIN EXECUTION
# =============================================================================

def main() -> None:
    print_section("EXECUTIVE DASHBOARD GENERATION STARTED")

    print_purpose_objective(
        purpose="Create the final executive dashboard for the ecommerce customer segmentation project.",
        objective="Consolidate diagnostics, clustering, targeting, and recommendations into one decision-ready HTML report.",
    )

    print_metric("Workflow", "Executive Dashboard Started")

    data = load_inputs()
    summary = create_executive_summary(data)
    figures = create_visuals(data)
    build_dashboard(data, summary, figures)

    print_section("PROCESS COMPLETED")
    print("Executive dashboard generated successfully.")
    print()
    print_metric("Status", "SUCCESS")
    print_metric("Executive Summary", project_path(EXECUTIVE_SUMMARY_FILE))
    print_metric("Executive Dashboard", project_path(EXECUTIVE_DASHBOARD_FILE))


if __name__ == "__main__":
    main()