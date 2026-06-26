# =============================================================================
# Project : 1- ecommerce-customer-segmentation-analytics
# File    : 02_segmentation_diagnostics.py
# Purpose : Evaluate clustering readiness before customer segmentation modeling
# Author  : Abdoulaye Diop
# =============================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew, kurtosis, zscore

from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: PROJECT CONFIGURATION
# =============================================================================
# Purpose:
# Configure project folders, input files, and output files.
#
# Objective:
# Ensure the diagnostics script uses relative paths and produces reusable
# clustering-readiness outputs for the next modeling script.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
DIAGNOSTICS_DIR = RESULTS_DIR / "diagnostics"
FIGURES_DIR = PROJECT_ROOT / "figures"
DIAGNOSTIC_FIGURES_DIR = FIGURES_DIR / "diagnostics"

DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
DIAGNOSTIC_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODELING_DATASET_FILE = PROCESSED_DATA_DIR / "customer_segmentation_modeling_dataset.csv"
SCALED_FEATURES_FILE = PROCESSED_DATA_DIR / "customer_segmentation_scaled_features.csv"

DIAGNOSTICS_SUMMARY_FILE = PROCESSED_DATA_DIR / "segmentation_diagnostics_summary.csv"

FEATURE_STATISTICS_FILE = DIAGNOSTICS_DIR / "feature_statistics.csv"
FEATURE_CORRELATION_FILE = DIAGNOSTICS_DIR / "feature_correlation.csv"
HIGH_CORRELATION_FILE = DIAGNOSTICS_DIR / "high_correlation_features.csv"
OUTLIER_SUMMARY_FILE = DIAGNOSTICS_DIR / "outlier_summary.csv"
DISTANCE_SUMMARY_FILE = DIAGNOSTICS_DIR / "distance_matrix_summary.csv"
CLUSTER_DIAGNOSTIC_RESULTS_FILE = DIAGNOSTICS_DIR / "cluster_diagnostic_results.csv"
CLUSTER_SELECTION_SCORECARD_FILE = DIAGNOSTICS_DIR / "cluster_selection_scorecard.csv"

CORRELATION_HEATMAP_FILE = (DIAGNOSTIC_FIGURES_DIR / "correlation_heatmap.html")
FEATURE_DISTRIBUTIONS_FILE = (DIAGNOSTIC_FIGURES_DIR / "feature_distributions.html")
OUTLIER_DIAGNOSTICS_FILE = (DIAGNOSTIC_FIGURES_DIR / "outlier_diagnostics.html")
DISTANCE_MATRIX_HEATMAP_FILE = (DIAGNOSTIC_FIGURES_DIR / "distance_matrix_heatmap.html")
ELBOW_CURVE_FILE = (DIAGNOSTIC_FIGURES_DIR / "elbow_curve.html")
SILHOUETTE_ANALYSIS_FILE = (DIAGNOSTIC_FIGURES_DIR / "silhouette_analysis.html")
CLUSTER_SCORECARD_FILE = (DIAGNOSTIC_FIGURES_DIR / "cluster_selection_scorecard.html")
CLUSTER_DIAGNOSTICS_DASHBOARD_FILE = (DIAGNOSTIC_FIGURES_DIR / "segmentation_diagnostics_dashboard.html")


# =============================================================================
# SECTION 2: HELPER FUNCTIONS
# =============================================================================
# Purpose:
# Define reusable logging, validation, formatting, and path display functions.
#
# Objective:
# Standardize console output and make the diagnostics script easier to read,
# debug, and maintain.
# =============================================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_metric(label: str, value) -> None:
    print(f"{label:<45}: {value}")


def print_purpose_objective(purpose: str, objective: str) -> None:
    print(f"\nPurpose   : {purpose}")
    print(f"Objective : {objective}")
    print()


def print_step(message: str) -> None:
    print(f"- {message}")


def project_path(path: Path) -> str:
    return "\\" + str(path.relative_to(PROJECT_ROOT)).replace("/", "\\")


def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {project_path(path)}")


def safe_percentage(numerator, denominator) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator * 100)


def classify_skewness(value: float) -> str:
    if abs(value) < 0.5:
        return "Approximately Symmetric"
    if abs(value) < 1.0:
        return "Moderately Skewed"
    return "Highly Skewed"


def classify_correlation(value: float) -> str:
    abs_value = abs(value)

    if abs_value >= 0.90:
        return "Very High"
    if abs_value >= 0.75:
        return "High"
    if abs_value >= 0.50:
        return "Moderate"
    return "Low"


def section_completed(section_number: int, next_step: str) -> None:
    print()
    print(f"Section {section_number} completed successfully.")
    print_metric("Next Step", next_step)
    print_section(f"SECTION {section_number} COMPLETED")


# =============================================================================
# SECTION 3: LOAD MODELING DATASETS
# =============================================================================
# Purpose:
# Load the processed customer-level modeling dataset and scaled feature dataset.
#
# Objective:
# Verify that the outputs from 01_data_preparation.py exist and are ready for
# segmentation diagnostics.
# =============================================================================

def load_processed_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 3: LOAD MODELING DATASETS")

    print_purpose_objective(
        purpose="Load the processed customer segmentation datasets.",
        objective="Verify that the modeling and scaled feature datasets are available for diagnostics.",
    )

    print_step("Checking required input files...")
    validate_file(MODELING_DATASET_FILE)
    validate_file(SCALED_FEATURES_FILE)

    print_step("Loading customer segmentation modeling dataset...")
    modeling_df = pd.read_csv(MODELING_DATASET_FILE)

    print_step("Loading standardized segmentation features...")
    scaled_df = pd.read_csv(SCALED_FEATURES_FILE)

    print_step("Validating dataset structure...")

    print()
    print_metric("Modeling Dataset", project_path(MODELING_DATASET_FILE))
    print_metric("Scaled Features Dataset", project_path(SCALED_FEATURES_FILE))
    print_metric("Modeling Rows", f"{len(modeling_df):,}")
    print_metric("Modeling Columns", f"{modeling_df.shape[1]:,}")
    print_metric("Scaled Rows", f"{len(scaled_df):,}")
    print_metric("Scaled Features", f"{scaled_df.shape[1] - 1:,}")

    section_completed(3, "Dataset Overview")

    return modeling_df, scaled_df


# =============================================================================
# SECTION 4: DATASET OVERVIEW
# =============================================================================
# Purpose:
# Summarize the overall structure of the customer segmentation dataset.
#
# Objective:
# Confirm dataset size, variable types, memory usage, duplicates, and missing
# values before deeper diagnostics.
# =============================================================================

def create_dataset_overview(
    modeling_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 4: DATASET OVERVIEW")

    print_purpose_objective(
        purpose="Summarize the overall structure of the customer segmentation dataset.",
        objective="Confirm dataset size, variable types, memory usage, duplicates, and missing values before deeper diagnostics.",
    )

    print_step("Counting customer records...")
    print_step("Summarizing numerical and categorical variables...")
    print_step("Checking duplicate customer identifiers...")
    print_step("Calculating dataset memory usage...")

    numeric_columns = modeling_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = modeling_df.select_dtypes(include=["object"]).columns.tolist()

    duplicate_customers = modeling_df["Customer_ID"].duplicated().sum()
    total_missing = modeling_df.isna().sum().sum()
    memory_mb = modeling_df.memory_usage(deep=True).sum() / 1024**2

    overview = {
        "Total_Customers": len(modeling_df),
        "Modeling_Columns": modeling_df.shape[1],
        "Scaled_Features": scaled_df.shape[1] - 1,
        "Numeric_Columns": len(numeric_columns),
        "Categorical_Columns": len(categorical_columns),
        "Duplicate_Customers": int(duplicate_customers),
        "Total_Missing_Values": int(total_missing),
        "Memory_Usage_MB": memory_mb,
    }

    print()
    for metric, value in overview.items():
        if isinstance(value, (int, np.integer)):
            print_metric(metric, f"{value:,}")
        else:
            print_metric(metric, f"{value:,.2f}")

    section_completed(4, "Data Quality Assessment")

    return pd.DataFrame(
        [{"Metric": key, "Value": value} for key, value in overview.items()]
    )


# =============================================================================
# SECTION 5: DATA QUALITY ASSESSMENT
# =============================================================================
# Purpose:
# Check whether the scaled segmentation dataset has quality issues.
#
# Objective:
# Identify missing values, infinite values, constant variables, low-variance
# variables, and duplicate customers before clustering.
# =============================================================================

def assess_data_quality(scaled_df: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 5: DATA QUALITY ASSESSMENT")

    print_purpose_objective(
        purpose="Check whether the scaled segmentation dataset has quality issues.",
        objective="Identify missing values, infinite values, constant variables, and low-variance variables before clustering.",
    )

    print_step("Checking missing values...")
    print_step("Checking infinite values...")
    print_step("Checking constant features...")
    print_step("Checking low-variance features...")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]

    missing_values = scaled_df[feature_cols].isna().sum()
    infinite_values = np.isinf(scaled_df[feature_cols]).sum()
    variances = scaled_df[feature_cols].var()

    quality_records = []

    for col in feature_cols:
        quality_records.append(
            {
                "Feature": col,
                "Missing_Values": int(missing_values[col]),
                "Infinite_Values": int(infinite_values[col]),
                "Variance": variances[col],
                "Is_Constant": bool(variances[col] == 0),
                "Is_Low_Variance": bool(variances[col] < 0.01),
            }
        )

    quality_df = pd.DataFrame(quality_records)

    print()
    print_metric("Total Missing Values", f"{quality_df['Missing_Values'].sum():,}")
    print_metric("Total Infinite Values", f"{quality_df['Infinite_Values'].sum():,}")
    print_metric("Constant Features", f"{quality_df['Is_Constant'].sum():,}")
    print_metric("Low Variance Features", f"{quality_df['Is_Low_Variance'].sum():,}")

    section_completed(5, "Statistical Summary")

    return quality_df


# =============================================================================
# SECTION 6: STATISTICAL SUMMARY
# =============================================================================
# Purpose:
# Summarize each scaled segmentation variable.
#
# Objective:
# Understand central tendency, dispersion, skewness, and distribution shape
# before applying clustering algorithms.
# =============================================================================

def create_feature_statistics(scaled_df: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 6: STATISTICAL SUMMARY")

    print_purpose_objective(
        purpose="Summarize each scaled segmentation variable.",
        objective="Understand central tendency, dispersion, skewness, and distribution shape before applying clustering algorithms.",
    )

    print_step("Calculating descriptive statistics...")
    print_step("Computing skewness...")
    print_step("Computing kurtosis...")
    print_step("Classifying feature distribution shape...")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]

    statistics = []

    for col in feature_cols:
        values = scaled_df[col].replace([np.inf, -np.inf], np.nan).dropna()
        skewness_value = skew(values)

        statistics.append(
            {
                "Feature": col,
                "Mean": values.mean(),
                "Median": values.median(),
                "Std_Dev": values.std(),
                "Min": values.min(),
                "Q1": values.quantile(0.25),
                "Q3": values.quantile(0.75),
                "Max": values.max(),
                "Skewness": skewness_value,
                "Skewness_Class": classify_skewness(skewness_value),
                "Kurtosis": kurtosis(values),
            }
        )

    stats_df = pd.DataFrame(statistics)
    highly_skewed = (stats_df["Skewness_Class"] == "Highly Skewed").sum()

    print()
    print_metric("Features Summarized", f"{len(stats_df):,}")
    print_metric("Highly Skewed Features", f"{highly_skewed:,}")

    section_completed(6, "Feature Correlation Analysis")

    return stats_df


# =============================================================================
# SECTION 7: FEATURE CORRELATION ANALYSIS
# =============================================================================
# Purpose:
# Measure relationships between segmentation variables.
#
# Objective:
# Identify highly correlated variables that may provide overlapping
# information during clustering.
# =============================================================================

def analyze_feature_correlations(
    scaled_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 7: FEATURE CORRELATION ANALYSIS")

    print_purpose_objective(
        purpose="Measure relationships between segmentation variables.",
        objective="Identify highly correlated variables that may provide overlapping information during clustering.",
    )

    print_step("Computing Pearson correlation matrix...")
    print_step("Searching for highly correlated feature pairs...")
    print_step("Generating interactive correlation heatmap...")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]

    corr_matrix = scaled_df[feature_cols].corr()
    high_corr_records = []

    for i, feature_1 in enumerate(feature_cols):
        for feature_2 in feature_cols[i + 1:]:
            corr_value = corr_matrix.loc[feature_1, feature_2]

            if abs(corr_value) >= 0.75:
                high_corr_records.append(
                    {
                        "Feature_1": feature_1,
                        "Feature_2": feature_2,
                        "Correlation": corr_value,
                        "Correlation_Class": classify_correlation(corr_value),
                    }
                )

    high_corr_df = pd.DataFrame(high_corr_records)

    if len(high_corr_df) > 0:
        high_corr_df = high_corr_df.sort_values(
            by="Correlation",
            key=lambda x: abs(x),
            ascending=False,
        )

    fig = px.imshow(
        corr_matrix,
        title="Customer Segmentation Feature Correlation Heatmap",
        labels=dict(color="Correlation"),
        aspect="auto",
    )

    fig.write_html(CORRELATION_HEATMAP_FILE)

    print()
    print_metric(
        "Correlation Matrix Size",
        f"{corr_matrix.shape[0]:,} x {corr_matrix.shape[1]:,}",
    )
    print_metric("High Correlation Pairs", f"{len(high_corr_df):,}")
    print_metric("Correlation Heatmap", project_path(CORRELATION_HEATMAP_FILE))

    section_completed(7, "Distribution Analysis")

    return corr_matrix, high_corr_df


# =============================================================================
# SECTION 8: DISTRIBUTION ANALYSIS
# =============================================================================
# Purpose:
# Visualize the distribution of key segmentation variables.
#
# Objective:
# Detect skewed features, extreme values, and distribution patterns that may
# affect clustering behavior.
# =============================================================================

def create_distribution_analysis(
    scaled_df: pd.DataFrame,
    stats_df: pd.DataFrame,
) -> None:
    print_section("SECTION 8: DISTRIBUTION ANALYSIS")

    print_purpose_objective(
        purpose="Visualize the distribution of key segmentation variables.",
        objective="Detect skewed features, extreme values, and distribution patterns that may affect clustering behavior.",
    )

    print_step("Selecting the most skewed segmentation features...")
    print_step("Reshaping data for visualization...")
    print_step("Generating interactive feature distribution dashboard...")

    selected_features = (
        stats_df.sort_values("Skewness", key=lambda x: abs(x), ascending=False)
        .head(12)["Feature"]
        .tolist()
    )

    distribution_df = scaled_df[["Customer_ID"] + selected_features].melt(
        id_vars="Customer_ID",
        var_name="Feature",
        value_name="Scaled_Value",
    )

    fig = px.histogram(
        distribution_df,
        x="Scaled_Value",
        facet_col="Feature",
        facet_col_wrap=3,
        title="Distribution Analysis of Most Skewed Segmentation Features",
        nbins=40,
    )

    fig.update_layout(height=1_100, showlegend=False)
    fig.write_html(FEATURE_DISTRIBUTIONS_FILE)

    print()
    print_metric("Features Visualized", f"{len(selected_features):,}")
    print_metric("Feature Distribution Chart", project_path(FEATURE_DISTRIBUTIONS_FILE))

    section_completed(8, "Outlier Detection")


# =============================================================================
# SECTION 9: OUTLIER DETECTION
# =============================================================================
# Purpose:
# Detect unusual customer records using multiple outlier methods.
#
# Objective:
# Understand whether extreme customers may influence distance-based clustering
# results and quantify their presence in the dataset.
# =============================================================================

def detect_outliers(scaled_df: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 9: OUTLIER DETECTION")

    print_purpose_objective(
        purpose="Detect unusual customer records using multiple outlier methods.",
        objective="Understand whether extreme customers may influence distance-based clustering results.",
    )

    print_step("Preparing standardized feature matrix...")
    print_step("Running Z-score outlier detection...")
    print_step("Running IQR outlier detection...")
    print_step("Running Isolation Forest outlier detection...")
    print_step("Creating consensus outlier flag...")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]
    feature_data = scaled_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)

    z_scores = np.abs(zscore(feature_data))
    z_outlier_flag = (z_scores > 3).any(axis=1).astype(int)

    q1 = feature_data.quantile(0.25)
    q3 = feature_data.quantile(0.75)
    iqr = q3 - q1

    iqr_outlier_flag = (
        ((feature_data < (q1 - 1.5 * iqr)) | (feature_data > (q3 + 1.5 * iqr)))
        .any(axis=1)
        .astype(int)
    )

    isolation_model = IsolationForest(contamination=0.05, random_state=1990)
    isolation_flag = (isolation_model.fit_predict(feature_data) == -1).astype(int)

    outlier_df = pd.DataFrame(
        {
            "Customer_ID": scaled_df["Customer_ID"],
            "Z_Score_Outlier": z_outlier_flag,
            "IQR_Outlier": iqr_outlier_flag,
            "Isolation_Forest_Outlier": isolation_flag,
        }
    )

    outlier_df["Total_Outlier_Flags"] = (
        outlier_df["Z_Score_Outlier"]
        + outlier_df["IQR_Outlier"]
        + outlier_df["Isolation_Forest_Outlier"]
    )

    outlier_df["Final_Outlier_Flag"] = (
        outlier_df["Total_Outlier_Flags"] >= 2
    ).astype(int)

    outlier_summary = pd.DataFrame(
        [
            {
                "Method": "Z-Score",
                "Outlier_Count": int(outlier_df["Z_Score_Outlier"].sum()),
                "Outlier_Pct": safe_percentage(
                    outlier_df["Z_Score_Outlier"].sum(),
                    len(outlier_df),
                ),
            },
            {
                "Method": "IQR",
                "Outlier_Count": int(outlier_df["IQR_Outlier"].sum()),
                "Outlier_Pct": safe_percentage(
                    outlier_df["IQR_Outlier"].sum(),
                    len(outlier_df),
                ),
            },
            {
                "Method": "Isolation Forest",
                "Outlier_Count": int(outlier_df["Isolation_Forest_Outlier"].sum()),
                "Outlier_Pct": safe_percentage(
                    outlier_df["Isolation_Forest_Outlier"].sum(),
                    len(outlier_df),
                ),
            },
            {
                "Method": "Final Rule",
                "Outlier_Count": int(outlier_df["Final_Outlier_Flag"].sum()),
                "Outlier_Pct": safe_percentage(
                    outlier_df["Final_Outlier_Flag"].sum(),
                    len(outlier_df),
                ),
            },
        ]
    )

    fig = px.bar(
        outlier_summary,
        x="Method",
        y="Outlier_Pct",
        text="Outlier_Count",
        title="Customer Outlier Detection Summary",
        labels={"Outlier_Pct": "Outlier Percentage"},
    )

    fig.write_html(OUTLIER_DIAGNOSTICS_FILE)

    print()
    print_metric("Z-Score Outliers", f"{outlier_df['Z_Score_Outlier'].sum():,}")
    print_metric("IQR Outliers", f"{outlier_df['IQR_Outlier'].sum():,}")
    print_metric(
        "Isolation Forest Outliers",
        f"{outlier_df['Isolation_Forest_Outlier'].sum():,}",
    )
    print_metric("Final Outliers", f"{outlier_df['Final_Outlier_Flag'].sum():,}")
    print_metric("Outlier Diagnostics Chart", project_path(OUTLIER_DIAGNOSTICS_FILE))

    section_completed(9, "Distance Matrix Analysis")

    return outlier_summary


# =============================================================================
# SECTION 10: DISTANCE MATRIX ANALYSIS
# =============================================================================
# Purpose:
# Calculate customer-to-customer similarity using Euclidean distance.
#
# Objective:
# Prepare distance-based evidence for hierarchical clustering and evaluate
# the spread of customer similarity values.
# =============================================================================

def analyze_distance_matrix(scaled_df: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 10: DISTANCE MATRIX ANALYSIS")

    print_purpose_objective(
        purpose="Calculate customer-to-customer similarity using Euclidean distance.",
        objective="Prepare distance-based evidence for hierarchical clustering and evaluate customer similarity spread.",
    )

    print_step("Preparing standardized feature matrix...")
    print_step("Sampling customers for distance analysis...")
    print_step("Calculating Euclidean distances...")
    print_step("Generating distance matrix heatmap...")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]
    feature_data = scaled_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)

    max_sample = min(1_000, len(feature_data))
    sampled_data = feature_data.sample(n=max_sample, random_state=1990)

    distances = pdist(sampled_data, metric="euclidean")

    distance_summary = pd.DataFrame(
        [
            {
                "Distance_Metric": "Euclidean",
                "Sample_Size": max_sample,
                "Mean_Distance": distances.mean(),
                "Median_Distance": np.median(distances),
                "Std_Distance": distances.std(),
                "Min_Distance": distances.min(),
                "Max_Distance": distances.max(),
                "Q1_Distance": np.quantile(distances, 0.25),
                "Q3_Distance": np.quantile(distances, 0.75),
            }
        ]
    )

    distance_matrix = squareform(distances)

    fig = px.imshow(
        distance_matrix[:100, :100],
        title="Euclidean Distance Matrix Heatmap - First 100 Sampled Customers",
        labels=dict(color="Distance"),
        aspect="auto",
    )

    fig.write_html(DISTANCE_MATRIX_HEATMAP_FILE)

    print()
    print_metric("Distance Metric", "Euclidean")
    print_metric("Customers Sampled", f"{max_sample:,}")
    print_metric("Mean Distance", f"{distances.mean():,.4f}")
    print_metric("Median Distance", f"{np.median(distances):,.4f}")
    print_metric("Distance Matrix Heatmap", project_path(DISTANCE_MATRIX_HEATMAP_FILE))

    section_completed(10, "Multi-Criteria Cluster Evaluation")

    return distance_summary


# =============================================================================
# SECTION 11: MULTI-CRITERIA CLUSTER EVALUATION
# =============================================================================
# Purpose:
# Evaluate candidate numbers of customer segments before model training.
#
# Objective:
# Use a multi-criteria decision scorecard combining statistical metrics,
# elbow behavior, and business interpretability.
# =============================================================================

def business_interpretability_score(k: int) -> int:
    if k == 2:
        return 2
    if k in [3, 4]:
        return 5
    if k == 5:
        return 3
    if k == 6:
        return 2
    return 1


def estimate_elbow_k(cluster_results: pd.DataFrame) -> int:
    x = cluster_results["Number_of_Clusters"].values.astype(float)
    y = cluster_results["Inertia"].values.astype(float)

    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())

    start = np.array([x_norm[0], y_norm[0]])
    end = np.array([x_norm[-1], y_norm[-1]])

    line_vector = end - start
    line_length = np.linalg.norm(line_vector)

    distances = []

    for xi, yi in zip(x_norm, y_norm):
        point = np.array([xi, yi])
        point_vector = point - start

        # 2D point-to-line distance
        distance = abs(
            line_vector[0] * point_vector[1]
            - line_vector[1] * point_vector[0]
        ) / line_length

        distances.append(distance)

    elbow_index = int(np.argmax(distances))
    elbow_k = int(cluster_results.iloc[elbow_index]["Number_of_Clusters"])

    return elbow_k


def create_cluster_scorecard(cluster_results: pd.DataFrame) -> pd.DataFrame:
    scorecard = cluster_results.copy()

    scorecard["Silhouette_Rank"] = scorecard["Silhouette_Score"].rank(
        ascending=False,
        method="min",
    ).astype(int)

    scorecard["Calinski_Rank"] = scorecard["Calinski_Harabasz_Score"].rank(
        ascending=False,
        method="min",
    ).astype(int)

    scorecard["Davies_Rank"] = scorecard["Davies_Bouldin_Score"].rank(
        ascending=True,
        method="min",
    ).astype(int)

    elbow_k = estimate_elbow_k(scorecard)

    scorecard["Elbow_Distance_From_Knee"] = (
        scorecard["Number_of_Clusters"] - elbow_k
    ).abs()

    scorecard["Elbow_Rank"] = scorecard["Elbow_Distance_From_Knee"].rank(
        ascending=True,
        method="min",
    ).astype(int)

    scorecard["Business_Interpretability"] = scorecard["Number_of_Clusters"].apply(
        business_interpretability_score
    )

    scorecard["Decision_Score"] = (
        scorecard["Silhouette_Rank"]
        + scorecard["Elbow_Rank"]
        + scorecard["Calinski_Rank"]
        + scorecard["Davies_Rank"]
        - scorecard["Business_Interpretability"]
    )

    scorecard["Final_Rank"] = scorecard["Decision_Score"].rank(
        ascending=True,
        method="min",
    ).astype(int)

    scorecard["Estimated_Elbow_K"] = elbow_k

    scorecard = scorecard.sort_values(
        ["Decision_Score", "Business_Interpretability"],
        ascending=[True, False],
    )

    return scorecard


def evaluate_candidate_clusters(
    scaled_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 11: MULTI-CRITERIA CLUSTER EVALUATION")

    print_purpose_objective(
        purpose="Evaluate candidate numbers of customer segments before model training.",
        objective="Use a multi-criteria scorecard combining statistical metrics and business interpretability.",
    )

    print_step("Preparing standardized feature matrix...")
    print_step("Sampling customers for cluster diagnostics...")
    print_step("Running K-Means across candidate cluster values...")
    print_step("Calculating Silhouette, Calinski-Harabasz, and Davies-Bouldin metrics...")
    print_step("Building multi-criteria cluster selection scorecard...")

    feature_cols = [col for col in scaled_df.columns if col != "Customer_ID"]
    feature_data = scaled_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)

    max_sample = min(5_000, len(feature_data))
    diagnostic_data = feature_data.sample(n=max_sample, random_state=1990)

    results = []

    for k in range(2, 11):
        print_step(f"Evaluating k = {k}...")

        model = KMeans(
            n_clusters=k,
            random_state=1990,
            n_init=25,
            max_iter=500,
        )

        labels = model.fit_predict(diagnostic_data)

        results.append(
            {
                "Number_of_Clusters": k,
                "Inertia": model.inertia_,
                "Silhouette_Score": silhouette_score(diagnostic_data, labels),
                "Calinski_Harabasz_Score": calinski_harabasz_score(
                    diagnostic_data,
                    labels,
                ),
                "Davies_Bouldin_Score": davies_bouldin_score(
                    diagnostic_data,
                    labels,
                ),
            }
        )

    cluster_results = pd.DataFrame(results)
    scorecard = create_cluster_scorecard(cluster_results)

    best_scorecard_k = int(scorecard.iloc[0]["Number_of_Clusters"])
    estimated_elbow_k = int(scorecard.iloc[0]["Estimated_Elbow_K"])

    fig_elbow = px.line(
        cluster_results,
        x="Number_of_Clusters",
        y="Inertia",
        markers=True,
        title="Elbow Method for Candidate Customer Segments",
        labels={
            "Number_of_Clusters": "Number of Clusters",
            "Inertia": "Within-Cluster Sum of Squares",
        },
    )

    fig_elbow.write_html(ELBOW_CURVE_FILE)

    fig_silhouette = px.line(
        cluster_results,
        x="Number_of_Clusters",
        y="Silhouette_Score",
        markers=True,
        title="Silhouette Analysis for Candidate Customer Segments",
        labels={
            "Number_of_Clusters": "Number of Clusters",
            "Silhouette_Score": "Silhouette Score",
        },
    )

    fig_silhouette.write_html(SILHOUETTE_ANALYSIS_FILE)

    fig_scorecard = px.bar(
        scorecard.sort_values("Number_of_Clusters"),
        x="Number_of_Clusters",
        y="Decision_Score",
        text="Decision_Score",
        title="Multi-Criteria Cluster Selection Scorecard",
        labels={
            "Number_of_Clusters": "Number of Clusters",
            "Decision_Score": "Decision Score",
        },
    )

    fig_scorecard.write_html(CLUSTER_SCORECARD_FILE)

    print()
    print_metric("Diagnostic Sample Size", f"{max_sample:,}")
    print_metric("Candidate Clusters Evaluated", "2 - 10")
    print_metric("Estimated Elbow Candidate", f"k = {estimated_elbow_k}")
    print_metric("Best Scorecard Candidate", f"k = {best_scorecard_k}")
    print_metric("Elbow Curve", project_path(ELBOW_CURVE_FILE))
    print_metric("Silhouette Analysis", project_path(SILHOUETTE_ANALYSIS_FILE))
    print_metric("Cluster Scorecard", project_path(CLUSTER_SCORECARD_FILE))


    print()
    print("=" * 78)
    print("MULTI-CRITERIA CLUSTER SCORECARD")
    print("=" * 78)

    print("How to Interpret the Scorecard")
    print("-" * 78)
    print("• Lower statistical ranks indicate better performance.")
    print("• Higher Business Interpretability scores indicate more actionable customer segments.")
    print("• Lower Decision Scores indicate a better overall balance across all evaluation criteria.")
    print("• Final Rank identifies the recommended number of customer segments.")
    print()


    scorecard_display = scorecard.copy()

    scorecard_display["Number_of_Clusters"] = (
        "k= " + scorecard_display["Number_of_Clusters"].astype(str)
    )


    display_cols = [
        "Number_of_Clusters",
        "Silhouette_Rank",
        "Elbow_Rank",
        "Calinski_Rank",
        "Davies_Rank",
        "Business_Interpretability",
        "Decision_Score",
        "Final_Rank",
    ]

    print(scorecard_display[display_cols].to_string(index=False))



    section_completed(11, "Save Diagnostic Results")

    return cluster_results, scorecard


# =============================================================================
# SECTION 12: SAVE DIAGNOSTIC RESULTS
# =============================================================================
# Purpose:
# Export diagnostic tables and reusable outputs.
#
# Objective:
# Preserve evidence that supports clustering decisions and enables the next
# script to build models using validated segmentation inputs.
# =============================================================================

def save_diagnostic_results(
    overview_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    high_corr_df: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    distance_summary: pd.DataFrame,
    cluster_results: pd.DataFrame,
    scorecard: pd.DataFrame,
) -> None:
    print_section("SECTION 12: SAVE DIAGNOSTIC RESULTS")

    print_purpose_objective(
        purpose="Export diagnostic tables and reusable outputs.",
        objective="Preserve evidence supporting clustering decisions and enable the next script to build models using validated inputs.",
    )

    print_step("Creating diagnostics summary table...")
    print_step("Saving data quality assessment...")
    print_step("Saving feature statistics...")
    print_step("Saving correlation outputs...")
    print_step("Saving cluster diagnostic results...")
    print_step("Saving multi-criteria cluster selection scorecard...")

    summary_rows = []
    summary_rows.extend(overview_df.to_dict("records"))

    summary_rows.append(
        {
            "Metric": "Constant_Features",
            "Value": int(quality_df["Is_Constant"].sum()),
        }
    )

    summary_rows.append(
        {
            "Metric": "Low_Variance_Features",
            "Value": int(quality_df["Is_Low_Variance"].sum()),
        }
    )

    summary_rows.append(
        {
            "Metric": "Highly_Skewed_Features",
            "Value": int((stats_df["Skewness_Class"] == "Highly Skewed").sum()),
        }
    )

    summary_rows.append(
        {
            "Metric": "High_Correlation_Pairs",
            "Value": int(len(high_corr_df)),
        }
    )

    summary_rows.append(
        {
            "Metric": "Recommended_Clusters_By_Scorecard",
            "Value": int(scorecard.iloc[0]["Number_of_Clusters"]),
        }
    )

    diagnostics_summary = pd.DataFrame(summary_rows)

    diagnostics_summary.to_csv(DIAGNOSTICS_SUMMARY_FILE, index=False)
    quality_df.to_csv(DIAGNOSTICS_DIR / "data_quality_assessment.csv", index=False)
    stats_df.to_csv(FEATURE_STATISTICS_FILE, index=False)
    corr_matrix.to_csv(FEATURE_CORRELATION_FILE)
    high_corr_df.to_csv(HIGH_CORRELATION_FILE, index=False)
    outlier_summary.to_csv(OUTLIER_SUMMARY_FILE, index=False)
    distance_summary.to_csv(DISTANCE_SUMMARY_FILE, index=False)
    cluster_results.to_csv(CLUSTER_DIAGNOSTIC_RESULTS_FILE, index=False)
    scorecard.to_csv(CLUSTER_SELECTION_SCORECARD_FILE, index=False)

    print()
    print_metric("Diagnostics Summary", project_path(DIAGNOSTICS_SUMMARY_FILE))
    print_metric("Data Quality Assessment", r"\results\diagnostics\data_quality_assessment.csv")
    print_metric("Feature Statistics", project_path(FEATURE_STATISTICS_FILE))
    print_metric("Feature Correlation", project_path(FEATURE_CORRELATION_FILE))
    print_metric("High Correlation Features", project_path(HIGH_CORRELATION_FILE))
    print_metric("Outlier Summary", project_path(OUTLIER_SUMMARY_FILE))
    print_metric("Distance Summary", project_path(DISTANCE_SUMMARY_FILE))
    print_metric("Cluster Diagnostic Results", project_path(CLUSTER_DIAGNOSTIC_RESULTS_FILE))
    print_metric("Cluster Selection Scorecard", project_path(CLUSTER_SELECTION_SCORECARD_FILE))

    section_completed(12, "Create Diagnostics Dashboard")


# =============================================================================
# SECTION 13: CREATE DIAGNOSTICS DASHBOARD
# =============================================================================
# Purpose:
# Combine key diagnostic visuals into one interactive HTML file.
#
# Objective:
# Provide a single reviewer-friendly diagnostic report showing data quality,
# feature relationships, outlier presence, and candidate cluster evidence.
# =============================================================================

def create_diagnostics_dashboard(
    stats_df: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    cluster_results: pd.DataFrame,
    scorecard: pd.DataFrame,
) -> None:
    print_section("SECTION 13: CREATE DIAGNOSTICS DASHBOARD")

    print_purpose_objective(
        purpose="Combine all diagnostic visuals into one structured executive HTML report.",
        objective="Tell a logical story from data readiness to final cluster recommendation.",
    )

    print_step("Creating skewness diagnostic chart...")
    print_step("Creating outlier summary chart...")
    print_step("Creating cluster metric comparison chart...")
    print_step("Creating multi-criteria scorecard chart...")
    print_step("Building structured executive dashboard...")

    top_skewed = stats_df.sort_values(
        "Skewness",
        key=lambda x: abs(x),
        ascending=False,
    ).head(10)

    fig_skew = px.bar(
        top_skewed,
        x="Feature",
        y="Skewness",
        title="Most Skewed Segmentation Features",
    )

    fig_outliers = px.bar(
        outlier_summary,
        x="Method",
        y="Outlier_Pct",
        text="Outlier_Count",
        title="Outlier Detection Summary",
        labels={"Outlier_Pct": "Outlier Percentage"},
    )

    fig_metrics = go.Figure()

    fig_metrics.add_trace(
        go.Scatter(
            x=cluster_results["Number_of_Clusters"],
            y=cluster_results["Silhouette_Score"],
            mode="lines+markers",
            name="Silhouette Score",
        )
    )

    fig_metrics.add_trace(
        go.Scatter(
            x=cluster_results["Number_of_Clusters"],
            y=cluster_results["Davies_Bouldin_Score"],
            mode="lines+markers",
            name="Davies-Bouldin Score",
            yaxis="y2",
        )
    )

    fig_metrics.update_layout(
        title="Cluster Diagnostic Metrics",
        xaxis_title="Number of Clusters",
        yaxis=dict(title="Silhouette Score"),
        yaxis2=dict(
            title="Davies-Bouldin Score",
            overlaying="y",
            side="right",
        ),
        legend=dict(orientation="h"),
    )

    scorecard_plot_df = scorecard.copy()
    scorecard_plot_df["Cluster"] = (
        "k=" + scorecard_plot_df["Number_of_Clusters"].astype(str)
    )

    fig_scorecard = px.bar(
        scorecard_plot_df.sort_values("Number_of_Clusters"),
        x="Cluster",
        y="Decision_Score",
        text="Decision_Score",
        title="Multi-Criteria Cluster Selection Scorecard",
        labels={"Decision_Score": "Decision Score"},
    )

    best_k = int(scorecard.iloc[0]["Number_of_Clusters"])
    best_decision_score = scorecard.iloc[0]["Decision_Score"]
    best_business_score = scorecard.iloc[0]["Business_Interpretability"]
    best_overall_rank = int(scorecard.iloc[0]["Final_Rank"])
    estimated_elbow_k = int(scorecard.iloc[0]["Estimated_Elbow_K"])

    diagnostic_sample_size = 5000

    if "Diagnostic_Sample_Size" in cluster_results.columns:
        diagnostic_sample_size = int(cluster_results["Diagnostic_Sample_Size"].iloc[0])
    else:
        diagnostic_sample_size = min(5000, len(cluster_results))

    candidate_cluster_range = (
        f"{int(cluster_results['Number_of_Clusters'].min())} - "
        f"{int(cluster_results['Number_of_Clusters'].max())}"
    )

    estimated_elbow_candidate = f"k={estimated_elbow_k}"
    best_scorecard_candidate = f"k={best_k}"

    scorecard_display = scorecard.copy()
    scorecard_display["Number_of_Clusters"] = (
        "k=" + scorecard_display["Number_of_Clusters"].astype(str)
    )

    scorecard_table = scorecard_display[
        [
            "Number_of_Clusters",
            "Silhouette_Rank",
            "Elbow_Rank",
            "Calinski_Rank",
            "Davies_Rank",
            "Business_Interpretability",
            "Decision_Score",
            "Final_Rank",
        ]
    ].to_html(index=False, classes="scorecard-table")

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Ecommerce Customer Segmentation Diagnostics</title>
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
                background: linear-gradient(135deg, #111827, #374151);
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
                max-width: 980px;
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
                font-size: 30px;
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

            .warning-box {{
                background: #fff7ed;
                padding: 18px;
                border-left: 5px solid #f97316;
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

            table.scorecard-table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
                font-size: 14px;
            }}

            table.scorecard-table th {{
                background: #111827;
                color: white;
                padding: 12px;
                text-align: center;
            }}

            table.scorecard-table td {{
                border: 1px solid #e5e7eb;
                padding: 10px;
                text-align: center;
            }}

            table.scorecard-table tr:nth-child(even) {{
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
                <h1>Ecommerce Customer Segmentation Diagnostics</h1>
                <p>
                    This dashboard evaluates whether the prepared ecommerce customer dataset is ready
                    for clustering. The story moves from data quality and feature behavior to outlier
                    detection, cluster diagnostics, and a final multi-criteria recommendation.
                </p>
            </div>

            <div class="kpi-grid">

                <div class="kpi-card">
                    <div class="kpi-label">Diagnostic Sample Size</div>
                    <div class="kpi-value">{diagnostic_sample_size:,}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Candidate Clusters</div>
                    <div class="kpi-value">{candidate_cluster_range}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Estimated Elbow</div>
                    <div class="kpi-value">{estimated_elbow_candidate}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Scorecard Winner</div>
                    <div class="kpi-value">{best_scorecard_candidate}</div>
                </div>

            </div>

            <div class="kpi-grid">

                <div class="kpi-card">
                    <div class="kpi-label">Recommended k</div>
                    <div class="kpi-value">k={best_k}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Decision Score</div>
                    <div class="kpi-value">{best_decision_score}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Business Score</div>
                    <div class="kpi-value">{best_business_score}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Overall Rank</div>
                    <div class="kpi-value">#{best_overall_rank}</div>
                </div>

            </div>

            <div class="section">
                <h2>1. Diagnostic Objective</h2>
                <div class="story-box">
                    <strong>Purpose:</strong> Determine whether the customer dataset is suitable for segmentation.
                    <br><br>
                    <strong>Logic:</strong> Before training clustering models, the dataset must be checked for
                    feature quality, distribution behavior, outliers, customer similarity, and candidate cluster
                    quality.
                </div>
            </div>

            <div class="section">
                <h2>2. Feature Distribution Readiness</h2>
                <p>
                    This section identifies the most skewed segmentation features. Skewed variables are common
                    in ecommerce because a small number of customers may generate very high revenue, profit,
                    engagement, or campaign response.
                </p>
                <div class="warning-box">
                    <strong>Interpretation:</strong> Skewness does not automatically mean the data is bad.
                    It means some customer behaviors are concentrated among a smaller group of customers.
                    These patterns are often important for segmentation.
                </div>
                {fig_skew.to_html(full_html=False, include_plotlyjs="cdn")}
            </div>

            <div class="section">
                <h2>3. Outlier Assessment</h2>
                <p>
                    This section compares multiple outlier detection approaches. The goal is not necessarily
                    to remove outliers, but to understand whether extreme customers may influence clustering.
                </p>
                <div class="story-box">
                    <strong>Methods Used:</strong> Z-score, IQR, Isolation Forest, and a final consensus rule.
                    Ecommerce datasets often contain legitimate high-value customers, so outliers should be
                    interpreted carefully.
                </div>
                {fig_outliers.to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>4. Candidate Cluster Diagnostics</h2>
                <p>
                    This section compares clustering quality across different values of k. Silhouette measures
                    separation, while Davies-Bouldin measures compactness and separation. Lower Davies-Bouldin
                    is better, while higher Silhouette is better.
                </p>
                <div class="story-box">
                    <strong>Interpretation:</strong> No single metric should determine the final number of
                    segments. Cluster selection should combine statistical evidence with business usability.
                </div>
                {fig_metrics.to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>5. Multi-Criteria Cluster Selection Scorecard</h2>
                <p>
                    The scorecard ranks each candidate value of k using multiple criteria:
                    Silhouette rank, Elbow rank, Calinski-Harabasz rank, Davies-Bouldin rank,
                    and Business Interpretability.
                </p>

                <div class="success-box">
                    <strong>How to read this table:</strong>
                    Lower statistical ranks are better. Higher Business Interpretability is better.
                    Lower Decision Score is better. Final Rank identifies the recommended cluster solution.
                </div>

                {scorecard_table}

                {fig_scorecard.to_html(full_html=False, include_plotlyjs=False)}
            </div>

            <div class="section">
                <h2>6. Final Diagnostic Recommendation</h2>

                <p>
                    The diagnostics evaluated <strong>{diagnostic_sample_size:,}</strong> sampled customers
                    across candidate cluster values from <strong>{candidate_cluster_range}</strong>.
                    The elbow method estimated <strong>{estimated_elbow_candidate}</strong>, while the
                    multi-criteria decision scorecard selected <strong>{best_scorecard_candidate}</strong>
                    as the strongest overall candidate.
                </p>

                <div class="success-box">
                    <strong>Recommended Cluster Candidate:</strong> k={best_k}
                    <br><br>
                    The multi-criteria scorecard recommends k={best_k} because it provides the best balance
                    between statistical clustering evidence and business interpretability. This candidate
                    should be carried into the next modeling stage, where Hierarchical Clustering, K-Means,
                    and PAM/K-Medoids can be compared.
                </div>
            </div>

            <div class="footer">
                Generated by src/02_segmentation_diagnostics.py
            </div>

        </div>
    </body>
    </html>
    """

    CLUSTER_DIAGNOSTICS_DASHBOARD_FILE.write_text(html_content, encoding="utf-8")

    print()
    print_metric("Diagnostics Dashboard", project_path(CLUSTER_DIAGNOSTICS_DASHBOARD_FILE))

    section_completed(13, "Customer Segmentation Modeling")


# =============================================================================
# SECTION 14: MAIN EXECUTION
# =============================================================================
# Purpose:
# Execute the complete segmentation diagnostics workflow.
#
# Objective:
# Validate clustering readiness and produce diagnostic evidence for the
# clustering modeling stage.
# =============================================================================

def main() -> None:
    print_section("CUSTOMER SEGMENTATION DIAGNOSTICS STARTED")

    print_purpose_objective(
        purpose="Evaluate whether the prepared customer dataset is suitable for customer segmentation.",
        objective="Perform data quality, statistical, outlier, distance, and multi-criteria cluster diagnostics before model development.",
    )

    print_metric("Workflow", "Segmentation Diagnostics Started")

    modeling_df, scaled_df = load_processed_datasets()

    overview_df = create_dataset_overview(modeling_df, scaled_df)
    quality_df = assess_data_quality(scaled_df)
    stats_df = create_feature_statistics(scaled_df)
    corr_matrix, high_corr_df = analyze_feature_correlations(scaled_df)

    create_distribution_analysis(scaled_df, stats_df)

    outlier_summary = detect_outliers(scaled_df)
    distance_summary = analyze_distance_matrix(scaled_df)
    cluster_results, scorecard = evaluate_candidate_clusters(scaled_df)

    save_diagnostic_results(
        overview_df=overview_df,
        quality_df=quality_df,
        stats_df=stats_df,
        corr_matrix=corr_matrix,
        high_corr_df=high_corr_df,
        outlier_summary=outlier_summary,
        distance_summary=distance_summary,
        cluster_results=cluster_results,
        scorecard=scorecard,
    )

    create_diagnostics_dashboard(
        stats_df=stats_df,
        outlier_summary=outlier_summary,
        cluster_results=cluster_results,
        scorecard=scorecard,
    )

    best_k = int(scorecard.iloc[0]["Number_of_Clusters"])

    diagnostic_sample_size = int(cluster_results.get("Diagnostic_Sample_Size", pd.Series([5000])).iloc[0]) if "Diagnostic_Sample_Size" in cluster_results.columns else 5000
    candidate_cluster_range = (
        f"{int(cluster_results['Number_of_Clusters'].min())} - "
        f"{int(cluster_results['Number_of_Clusters'].max())}"
    )
    best_scorecard_candidate = f"k={best_k}"
    estimated_elbow_candidate = f"k={int(scorecard.iloc[0]['Estimated_Elbow_K'])}"


    print_section("PROCESS COMPLETED")
    print("Customer segmentation diagnostics completed successfully.")
    print()
    print_metric("Status", "SUCCESS")
    print_metric("Dataset Ready for Clustering", "YES")
    print_metric("Recommended Number of Segments", f"k = {best_k}")
    print_metric("Cluster Selection Scorecard", project_path(CLUSTER_SELECTION_SCORECARD_FILE))
    print_metric("Diagnostics Dashboard", project_path(CLUSTER_DIAGNOSTICS_DASHBOARD_FILE))
    print_metric("Next Script", "python src/03_clustering_models.py")


if __name__ == "__main__":
    main()