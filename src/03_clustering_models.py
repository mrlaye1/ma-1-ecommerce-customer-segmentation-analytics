# =============================================================================
# Project : 1- ecommerce-customer-segmentation-analytics
# File    : 03_clustering_models.py
# Purpose : Build, compare, and select customer segmentation clustering models
# Author  : Abdoulaye Diop
# =============================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from scipy.spatial.distance import cdist

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff

warnings.filterwarnings("ignore")

try:
    from sklearn_extra.cluster import KMedoids
    SKLEARN_EXTRA_AVAILABLE = True
except ImportError:
    SKLEARN_EXTRA_AVAILABLE = False


# =============================================================================
# SECTION 1: PROJECT CONFIGURATION
# =============================================================================
# Purpose:
# Configure project folders, input files, output files, and modeling settings.
#
# Objective:
# Ensure the clustering script uses relative paths and saves reusable outputs
# for targeting analysis and the executive dashboard.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
CLUSTERING_DIR = RESULTS_DIR / "clustering"
DIAGNOSTICS_DIR = RESULTS_DIR / "diagnostics"
FIGURES_DIR = PROJECT_ROOT / "figures"
CLUSTERING_FIGURES_DIR = FIGURES_DIR / "clustering"

CLUSTERING_DIR.mkdir(parents=True, exist_ok=True)
CLUSTERING_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODELING_DATASET_FILE = PROCESSED_DATA_DIR / "customer_segmentation_modeling_dataset.csv"
SCALED_FEATURES_FILE = PROCESSED_DATA_DIR / "customer_segmentation_scaled_features.csv"
CLUSTER_SELECTION_SCORECARD_FILE = DIAGNOSTICS_DIR / "cluster_selection_scorecard.csv"

HIERARCHICAL_ASSIGNMENTS_FILE = CLUSTERING_DIR / "hierarchical_cluster_assignments.csv"
KMEANS_ASSIGNMENTS_FILE = CLUSTERING_DIR / "kmeans_cluster_assignments.csv"
PAM_ASSIGNMENTS_FILE = CLUSTERING_DIR / "pam_cluster_assignments.csv"
MODEL_COMPARISON_FILE = CLUSTERING_DIR / "clustering_model_comparison.csv"
FINAL_SEGMENTS_FILE = CLUSTERING_DIR / "final_customer_segments.csv"
FINAL_PROFILES_FILE = CLUSTERING_DIR / "final_segment_profiles.csv"
ALL_PROFILES_FILE = CLUSTERING_DIR / "all_model_cluster_profiles.csv"

DENDROGRAM_FILE = CLUSTERING_FIGURES_DIR / "hierarchical_dendrogram.html"
PCA_CLUSTER_FILE = CLUSTERING_FIGURES_DIR / "pca_cluster_projection.html"
MODEL_COMPARISON_CHART_FILE = CLUSTERING_FIGURES_DIR / "clustering_model_comparison.html"
SEGMENT_PROFILE_HEATMAP_FILE = CLUSTERING_FIGURES_DIR / "final_segment_profile_heatmap.html"


RANDOM_STATE = 1990
MAX_HIERARCHICAL_SAMPLE = 3000
MAX_DENDROGRAM_SAMPLE = 250
MAX_PAM_SAMPLE = 3000


# =============================================================================
# SECTION 2: HELPER FUNCTIONS
# =============================================================================
# Purpose:
# Define reusable logging, validation, formatting, and modeling utility functions.
#
# Objective:
# Standardize console output and keep the clustering workflow readable,
# reproducible, and easy to debug.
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


def section_completed(section_number: int, next_step: str) -> None:
    print()
    print(f"Section {section_number} completed successfully.")
    print_metric("Next Step", next_step)
    print_section(f"SECTION {section_number} COMPLETED")


def clean_cluster_label(label: int) -> str:
    return f"Segment {int(label)}"


def safe_metric(metric_function, x_data, labels):
    try:
        if len(set(labels)) <= 1:
            return np.nan
        return metric_function(x_data, labels)
    except Exception:
        return np.nan


# =============================================================================
# SECTION 3: LOAD INPUT DATASETS
# =============================================================================
# Purpose:
# Load prepared modeling data, scaled clustering features, and diagnostic
# scorecard results.
#
# Objective:
# Use the validated outputs from earlier scripts as the single source of truth
# for clustering model development.
# =============================================================================

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 3: LOAD INPUT DATASETS")

    print_purpose_objective(
        purpose="Load processed customer segmentation inputs.",
        objective="Verify that the modeling dataset, scaled features, and cluster scorecard are available.",
    )

    print_step("Checking required input files...")
    validate_file(MODELING_DATASET_FILE)
    validate_file(SCALED_FEATURES_FILE)
    validate_file(CLUSTER_SELECTION_SCORECARD_FILE)

    print_step("Loading customer-level modeling dataset...")
    modeling_df = pd.read_csv(MODELING_DATASET_FILE)

    print_step("Loading scaled segmentation features...")
    scaled_df = pd.read_csv(SCALED_FEATURES_FILE)

    print_step("Loading multi-criteria cluster selection scorecard...")
    scorecard_df = pd.read_csv(CLUSTER_SELECTION_SCORECARD_FILE)

    print()
    print_metric("Modeling Dataset", project_path(MODELING_DATASET_FILE))
    print_metric("Scaled Features Dataset", project_path(SCALED_FEATURES_FILE))
    print_metric("Cluster Scorecard", project_path(CLUSTER_SELECTION_SCORECARD_FILE))
    print_metric("Customer Records", f"{len(scaled_df):,}")
    print_metric("Segmentation Features", f"{scaled_df.shape[1] - 1:,}")

    section_completed(3, "Determine Modeling Strategy")

    return modeling_df, scaled_df, scorecard_df


# =============================================================================
# SECTION 4: DETERMINE MODELING STRATEGY
# =============================================================================
# Purpose:
# Determine the recommended number of clusters and candidate values to model.
#
# Objective:
# Use the diagnostic scorecard to guide clustering while still comparing
# nearby segment solutions for robustness.
# =============================================================================

def determine_modeling_strategy(scorecard_df: pd.DataFrame) -> tuple[int, list[int]]:
    print_section("SECTION 4: DETERMINE MODELING STRATEGY")

    print_purpose_objective(
        purpose="Select the candidate cluster values for model development.",
        objective="Use the multi-criteria diagnostics scorecard to identify the recommended k and nearby alternatives.",
    )


    # -------------------------------------------------------------------------
    # IMPORTANT CLARIFICATION
    # -------------------------------------------------------------------------

    print()
    print("Important Clarification")
    print("-" * 78)
    print(
        "The recommended number of customer segments was determined in "
        "src/02_segmentation_diagnostics.py using a multi-criteria decision "
        "framework that combines statistical metrics and business interpretability."
    )
    print()

    print(
        "This script has a different objective. Rather than determining the "
        "optimal number of clusters again, it evaluates how different clustering "
        "algorithms perform around the recommended solution."
    )
    print()

    print(
        "For robustness, the recommended cluster count and its neighboring values "
        "(recommended k ± 1) are evaluated across Hierarchical, K-Means, and "
        "PAM/K-Medoids clustering."
    )
    print()

    print(
        "This allows analysts to verify that the recommended segmentation remains "
        "stable across different algorithms and nearby cluster counts before "
        "selecting the final production model."
    )
    print()


    print_step("Sorting scorecard by final rank...")
    scorecard_sorted = scorecard_df.sort_values(["Final_Rank", "Decision_Score"])

    recommended_k = int(scorecard_sorted.iloc[0]["Number_of_Clusters"])

    candidate_ks = sorted(
        list(
            set(
                [
                    recommended_k,
                    max(2, recommended_k - 1),
                    recommended_k + 1,
                ]
            )
        )
    )

    print()
    print_metric("Recommended k", f"k={recommended_k}")
    print_metric("Candidate k Values", ", ".join([f"k={k}" for k in candidate_ks]))
    print_metric("Modeling Logic", "Compare recommended k against nearby alternatives")

    section_completed(4, "Prepare Feature Matrix")

    return recommended_k, candidate_ks


# =============================================================================
# SECTION 5: PREPARE FEATURE MATRIX
# =============================================================================
# Purpose:
# Prepare the standardized numerical feature matrix used by all clustering
# algorithms.
#
# Objective:
# Ensure every model uses the same features, customer IDs, and preprocessing
# assumptions.
# =============================================================================

def prepare_feature_matrix(scaled_df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, np.ndarray]:
    print_section("SECTION 5: PREPARE FEATURE MATRIX")

    print_purpose_objective(
        purpose="Prepare standardized clustering inputs.",
        objective="Separate customer identifiers from scaled numerical features and remove invalid values.",
    )

    print_step("Extracting Customer_ID column...")
    customer_ids = scaled_df["Customer_ID"].copy()

    print_step("Extracting scaled segmentation features...")
    feature_df = scaled_df.drop(columns=["Customer_ID"]).copy()

    print_step("Replacing infinite and missing values...")
    feature_df = feature_df.replace([np.inf, -np.inf], 0).fillna(0)

    x_data = feature_df.values

    print()
    print_metric("Customers", f"{len(customer_ids):,}")
    print_metric("Features", f"{feature_df.shape[1]:,}")
    print_metric("Missing Values After Cleaning", f"{feature_df.isna().sum().sum():,}")

    section_completed(5, "Hierarchical Clustering")

    return customer_ids, feature_df, x_data


# =============================================================================
# SECTION 6: HIERARCHICAL CLUSTERING
# =============================================================================
# Purpose:
# Build customer segments using Ward hierarchical clustering.
#
# Objective:
# Generate interpretable distance-based clusters and a dendrogram while using
# scalable assignment logic for larger customer datasets.
# =============================================================================

def run_hierarchical_clustering(
    customer_ids: pd.Series,
    x_data: np.ndarray,
    candidate_ks: list[int],
) -> tuple[pd.DataFrame, list[dict]]:
    print_section("SECTION 6: HIERARCHICAL CLUSTERING")

    print_purpose_objective(
        purpose="Run Ward hierarchical clustering.",
        objective="Create hierarchical cluster assignments and evaluate each candidate k using the same validation metrics.",
    )

    n_customers = len(customer_ids)
    sample_size = min(MAX_HIERARCHICAL_SAMPLE, n_customers)

    print_step(f"Sampling {sample_size:,} customers for hierarchical fitting...")
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(n_customers, size=sample_size, replace=False)

    x_sample = x_data[sample_indices]
    sample_customer_ids = customer_ids.iloc[sample_indices].reset_index(drop=True)

    print_step("Computing Ward linkage on sampled customers...")
    linkage_matrix = linkage(x_sample, method="ward")

    assignments = pd.DataFrame({"Customer_ID": customer_ids})
    comparison_records = []

    for k in candidate_ks:
        print_step(f"Creating hierarchical solution for k={k}...")

        sample_labels = fcluster(linkage_matrix, t=k, criterion="maxclust")

        centroids = []

        for cluster_id in sorted(np.unique(sample_labels)):
            centroids.append(x_sample[sample_labels == cluster_id].mean(axis=0))

        centroids = np.vstack(centroids)

        full_distances = cdist(x_data, centroids, metric="euclidean")
        full_labels = np.argmin(full_distances, axis=1) + 1

        assignments[f"Hierarchical_k{k}"] = full_labels

        comparison_records.append(
            {
                "Model": "Hierarchical",
                "Number_of_Clusters": k,
                "Silhouette_Score": safe_metric(silhouette_score, x_data, full_labels),
                "Calinski_Harabasz_Score": safe_metric(calinski_harabasz_score, x_data, full_labels),
                "Davies_Bouldin_Score": safe_metric(davies_bouldin_score, x_data, full_labels),
                "Largest_Cluster_Share_Pct": pd.Series(full_labels).value_counts(normalize=True).max() * 100,
                "Smallest_Cluster_Share_Pct": pd.Series(full_labels).value_counts(normalize=True).min() * 100,
                "Method_Note": "Ward linkage fitted on sample; full customers assigned to nearest hierarchical centroid.",
            }
        )

    print_step("Generating dendrogram sample...")
    dendro_sample_size = min(MAX_DENDROGRAM_SAMPLE, sample_size)
    dendro_data = x_sample[:dendro_sample_size]

    fig_dendro = ff.create_dendrogram(
        dendro_data,
        orientation="bottom",
        linkagefun=lambda x: linkage(x, method="ward"),
    )

    fig_dendro.update_layout(
        title="Hierarchical Clustering Dendrogram - Sampled Customers",
        xaxis_title="Sampled Customers",
        yaxis_title="Ward Distance",
        height=700,
    )

    fig_dendro.write_html(DENDROGRAM_FILE)

    print()
    print_metric("Hierarchical Sample Size", f"{sample_size:,}")
    print_metric("Dendrogram Sample Size", f"{dendro_sample_size:,}")
    print_metric("Dendrogram", project_path(DENDROGRAM_FILE))

    section_completed(6, "K-Means Clustering")

    return assignments, comparison_records


# =============================================================================
# SECTION 7: K-MEANS CLUSTERING
# =============================================================================
# Purpose:
# Build customer segments using K-Means clustering.
#
# Objective:
# Generate scalable centroid-based customer segments and evaluate candidate
# solutions against hierarchical and PAM/K-Medoids models.
# =============================================================================

def run_kmeans_clustering(
    customer_ids: pd.Series,
    x_data: np.ndarray,
    candidate_ks: list[int],
) -> tuple[pd.DataFrame, list[dict]]:
    print_section("SECTION 7: K-MEANS CLUSTERING")

    print_purpose_objective(
        purpose="Run K-Means clustering.",
        objective="Create centroid-based customer segments and evaluate each candidate k.",
    )

    assignments = pd.DataFrame({"Customer_ID": customer_ids})
    comparison_records = []

    for k in candidate_ks:
        print_step(f"Training K-Means model for k={k}...")

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=50,
            max_iter=500,
        )

        labels = model.fit_predict(x_data) + 1

        assignments[f"KMeans_k{k}"] = labels

        comparison_records.append(
            {
                "Model": "K-Means",
                "Number_of_Clusters": k,
                "Silhouette_Score": safe_metric(silhouette_score, x_data, labels),
                "Calinski_Harabasz_Score": safe_metric(calinski_harabasz_score, x_data, labels),
                "Davies_Bouldin_Score": safe_metric(davies_bouldin_score, x_data, labels),
                "Largest_Cluster_Share_Pct": pd.Series(labels).value_counts(normalize=True).max() * 100,
                "Smallest_Cluster_Share_Pct": pd.Series(labels).value_counts(normalize=True).min() * 100,
                "Method_Note": "Full-data K-Means clustering.",
            }
        )

    print()
    print_metric("K-Means Models Trained", f"{len(candidate_ks):,}")

    section_completed(7, "PAM / K-Medoids Clustering")

    return assignments, comparison_records


# =============================================================================
# SECTION 8: PAM / K-MEDOIDS CLUSTERING
# =============================================================================
# Purpose:
# Build customer segments using PAM/K-Medoids clustering.
#
# Objective:
# Compare a robust medoid-based clustering approach against hierarchical and
# K-Means models.
# =============================================================================

def run_pam_clustering(
    customer_ids: pd.Series,
    x_data: np.ndarray,
    candidate_ks: list[int],
) -> tuple[pd.DataFrame, list[dict]]:
    print_section("SECTION 8: PAM / K-MEDOIDS CLUSTERING")

    print_purpose_objective(
        purpose="Run PAM/K-Medoids clustering.",
        objective="Create medoid-based customer segments and evaluate their quality against other clustering methods.",
    )

    n_customers = len(customer_ids)
    sample_size = min(MAX_PAM_SAMPLE, n_customers)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(n_customers, size=sample_size, replace=False)

    x_sample = x_data[sample_indices]

    assignments = pd.DataFrame({"Customer_ID": customer_ids})
    comparison_records = []

    if SKLEARN_EXTRA_AVAILABLE:
        print_step("Using sklearn-extra KMedoids implementation...")
    else:
        print_step("sklearn-extra not found. Using K-Means medoid approximation fallback...")

    for k in candidate_ks:
        print_step(f"Training PAM/K-Medoids solution for k={k}...")

        if SKLEARN_EXTRA_AVAILABLE:
            model = KMedoids(
                n_clusters=k,
                metric="euclidean",
                method="pam",
                init="k-medoids++",
                random_state=RANDOM_STATE,
            )

            sample_labels = model.fit_predict(x_sample)
            medoids = model.cluster_centers_

        else:
            fallback_model = KMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                n_init=25,
                max_iter=500,
            )

            sample_labels = fallback_model.fit_predict(x_sample)
            centers = fallback_model.cluster_centers_

            medoid_indices = []

            for cluster_id in range(k):
                cluster_points = x_sample[sample_labels == cluster_id]
                distances = cdist(cluster_points, centers[cluster_id].reshape(1, -1))
                local_medoid_index = int(np.argmin(distances))
                global_medoid_index = np.where(sample_labels == cluster_id)[0][local_medoid_index]
                medoid_indices.append(global_medoid_index)

            medoids = x_sample[medoid_indices]

        full_distances = cdist(x_data, medoids, metric="euclidean")
        full_labels = np.argmin(full_distances, axis=1) + 1

        assignments[f"PAM_k{k}"] = full_labels

        comparison_records.append(
            {
                "Model": "PAM/K-Medoids",
                "Number_of_Clusters": k,
                "Silhouette_Score": safe_metric(silhouette_score, x_data, full_labels),
                "Calinski_Harabasz_Score": safe_metric(calinski_harabasz_score, x_data, full_labels),
                "Davies_Bouldin_Score": safe_metric(davies_bouldin_score, x_data, full_labels),
                "Largest_Cluster_Share_Pct": pd.Series(full_labels).value_counts(normalize=True).max() * 100,
                "Smallest_Cluster_Share_Pct": pd.Series(full_labels).value_counts(normalize=True).min() * 100,
                "Method_Note": (
                    "PAM/K-Medoids fitted on sample and assigned to nearest medoid."
                    if SKLEARN_EXTRA_AVAILABLE
                    else "K-Means medoid approximation fallback; install scikit-learn-extra for true PAM."
                ),
            }
        )

    print()
    print_metric("PAM Sample Size", f"{sample_size:,}")
    print_metric("PAM Engine", "sklearn-extra KMedoids" if SKLEARN_EXTRA_AVAILABLE else "K-Means medoid approximation")

    section_completed(8, "Compare Clustering Models")

    return assignments, comparison_records


# =============================================================================
# SECTION 9: COMPARE CLUSTERING MODELS
# =============================================================================
# Purpose:
# Compare clustering algorithms using common validation metrics and cluster
# balance.
#
# Objective:
# Select the model that provides the best balance of statistical quality,
# practical interpretability, and stable segment sizes.
# =============================================================================

def compare_models(comparison_records: list[dict], recommended_k: int) -> pd.DataFrame:
    print_section("SECTION 9: COMPARE CLUSTERING MODELS")

    print_purpose_objective(
        purpose="Compare candidate clustering models.",
        objective="Rank Hierarchical, K-Means, and PAM/K-Medoids solutions using shared evaluation metrics.",
    )

    print_step("Creating model comparison table...")
    comparison_df = pd.DataFrame(comparison_records)

    print_step("Ranking statistical metrics...")

    comparison_df["Silhouette_Rank"] = comparison_df["Silhouette_Score"].rank(
        ascending=False,
        method="min",
    )

    comparison_df["Calinski_Rank"] = comparison_df["Calinski_Harabasz_Score"].rank(
        ascending=False,
        method="min",
    )

    comparison_df["Davies_Rank"] = comparison_df["Davies_Bouldin_Score"].rank(
        ascending=True,
        method="min",
    )

    comparison_df["Balance_Gap_Pct"] = (
        comparison_df["Largest_Cluster_Share_Pct"]
        - comparison_df["Smallest_Cluster_Share_Pct"]
    )

    comparison_df["Balance_Rank"] = comparison_df["Balance_Gap_Pct"].rank(
        ascending=True,
        method="min",
    )

    comparison_df["Recommended_K_Bonus"] = np.where(
        comparison_df["Number_of_Clusters"] == recommended_k,
        -2,
        0,
    )

    comparison_df["Model_Decision_Score"] = (
        comparison_df["Silhouette_Rank"]
        + comparison_df["Calinski_Rank"]
        + comparison_df["Davies_Rank"]
        + comparison_df["Balance_Rank"]
        + comparison_df["Recommended_K_Bonus"]
    )

    comparison_df["Overall_Rank"] = comparison_df["Model_Decision_Score"].rank(
        ascending=True,
        method="min",
    ).astype(int)

    comparison_df = comparison_df.sort_values(
        ["Overall_Rank", "Model_Decision_Score"]
    )

    print()
    print_metric("Models Compared", f"{len(comparison_df):,}")
    print_metric("Best Model", comparison_df.iloc[0]["Model"])
    print_metric("Best k", f"k={int(comparison_df.iloc[0]['Number_of_Clusters'])}")

    comparison_display = comparison_df.copy()

    comparison_display["Cluster"] = (
        "k=" + comparison_display["Number_of_Clusters"].astype(int).astype(str)
    )

    numeric_display_cols = [
        "Silhouette_Score",
        "Calinski_Harabasz_Score",
        "Davies_Bouldin_Score",
        "Largest_Cluster_Share_Pct",
        "Smallest_Cluster_Share_Pct",
        "Balance_Gap_Pct",
        "Model_Decision_Score",
    ]

    for col in numeric_display_cols:
        comparison_display[col] = pd.to_numeric(
            comparison_display[col],
            errors="coerce",
        ).map(lambda x: f"{x:,.3f}" if pd.notna(x) else "N/A")

    display_cols = [
        "Model",
        "Cluster",
        "Silhouette_Score",
        "Calinski_Harabasz_Score",
        "Davies_Bouldin_Score",
        "Largest_Cluster_Share_Pct",
        "Smallest_Cluster_Share_Pct",
        "Balance_Gap_Pct",
        "Model_Decision_Score",
        "Overall_Rank",
    ]

    print()
    print("=" * 78)
    print("CLUSTERING MODEL COMPARISON TABLE")
    print("=" * 78)
    print()
    print("How to read this table:")
    print("- Higher Silhouette Score is better.")
    print("- Higher Calinski-Harabasz Score is better.")
    print("- Lower Davies-Bouldin Score is better.")
    print("- Lower Balance Gap means cluster sizes are more balanced.")
    print("- Lower Model Decision Score is better.")
    print("- Overall Rank = 1 identifies the best clustering model.")
    print()

    print(comparison_display[display_cols].head(15).to_string(index=False))

    best_row = comparison_df.iloc[0]

    print()
    print("=" * 78)
    print("BEST MODEL SELECTED")
    print("=" * 78)
    print_metric("Best Model", best_row["Model"])
    print_metric("Best Cluster Count", f"k={int(best_row['Number_of_Clusters'])}")
    print_metric("Silhouette Score", f"{best_row['Silhouette_Score']:.3f}")
    print_metric("Calinski-Harabasz Score", f"{best_row['Calinski_Harabasz_Score']:,.3f}")
    print_metric("Davies-Bouldin Score", f"{best_row['Davies_Bouldin_Score']:.3f}")
    print_metric("Largest Cluster Share", f"{best_row['Largest_Cluster_Share_Pct']:.3f}%")
    print_metric("Smallest Cluster Share", f"{best_row['Smallest_Cluster_Share_Pct']:.3f}%")
    print_metric("Cluster Balance Gap", f"{best_row['Balance_Gap_Pct']:.3f}%")
    print_metric("Model Decision Score", f"{best_row['Model_Decision_Score']:.3f}")
    print_metric("Overall Rank", int(best_row["Overall_Rank"]))

    section_completed(9, "Create Final Segment Assignments")

    return comparison_df


# =============================================================================
# SECTION 10: CREATE FINAL SEGMENT ASSIGNMENTS
# =============================================================================
# Purpose:
# Select the best clustering solution and create final customer segment labels.
#
# Objective:
# Produce one final customer segmentation dataset for targeting and executive
# reporting.
# =============================================================================

def create_final_segments(
    modeling_df: pd.DataFrame,
    hierarchical_assignments: pd.DataFrame,
    kmeans_assignments: pd.DataFrame,
    pam_assignments: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str, int, str]:
    print_section("SECTION 10: CREATE FINAL SEGMENT ASSIGNMENTS")

    print_purpose_objective(
        purpose="Create final customer segment assignments.",
        objective="Use the best-ranked clustering model as the official segmentation solution.",
    )

    best_model = comparison_df.iloc[0]["Model"]
    best_k = int(comparison_df.iloc[0]["Number_of_Clusters"])

    if best_model == "Hierarchical":
        source_df = hierarchical_assignments
        label_col = f"Hierarchical_k{best_k}"
    elif best_model == "K-Means":
        source_df = kmeans_assignments
        label_col = f"KMeans_k{best_k}"
    else:
        source_df = pam_assignments
        label_col = f"PAM_k{best_k}"

    print_step(f"Selecting best model: {best_model} with k={best_k}...")
    print_step("Creating final segment labels...")
    print_step("Merging segment labels into modeling dataset...")

    final_segments = modeling_df.merge(
        source_df[["Customer_ID", label_col]],
        on="Customer_ID",
        how="left",
    )

    final_segments = final_segments.rename(columns={label_col: "Final_Segment_ID"})
    final_segments["Final_Segment"] = final_segments["Final_Segment_ID"].apply(clean_cluster_label)
    final_segments["Selected_Model"] = best_model
    final_segments["Selected_k"] = best_k

    print()
    print_metric("Selected Model", best_model)
    print_metric("Selected k", f"k={best_k}")
    print_metric("Final Segment Column", "Final_Segment")

    section_completed(10, "Create Segment Profiles")

    return final_segments, best_model, best_k, label_col


# =============================================================================
# SECTION 11: CREATE SEGMENT PROFILES
# =============================================================================
# Purpose:
# Profile the final customer segments using business-facing variables.
#
# Objective:
# Translate cluster assignments into meaningful segment-level summaries that
# support targeting and marketing decisions.
# =============================================================================

def create_segment_profiles(final_segments: pd.DataFrame) -> pd.DataFrame:
    print_section("SECTION 11: CREATE SEGMENT PROFILES")

    print_purpose_objective(
        purpose="Create business profiles for final customer segments.",
        objective="Summarize revenue, profit, engagement, loyalty, satisfaction, and risk indicators by segment.",
    )

    profile_features = [
        "Age",
        "Annual_Income_USD",
        "Loyalty_Points",
        "Average_Order_Value_USD",
        "Orders_Last_12M",
        "Lifetime_Spend_USD",
        "Return_Rate_Pct",
        "Website_Visits_Last_12M",
        "Satisfaction_Score",
        "Sales_Total_Revenue_USD",
        "Sales_Total_Profit_USD",
        "Sales_Profit_Margin_Pct",
        "Sales_Completed_Order_Rate",
        "Sales_Returned_Order_Rate",
        "Browsing_Total_Sessions",
        "Browsing_Purchase_Completion_Rate",
        "Browsing_Bounce_Rate",
        "Campaign_Conversion_Rate",
        "Campaign_Profit_USD",
        "Review_Avg_Rating",
        "Total_Customer_Value_USD",
        "Total_Customer_Profit_USD",
        "Overall_Engagement_Score",
        "Digital_Conversion_Rate",
        "Profitability_Score",
        "Loyalty_Value_Index",
        "Retention_Risk_Score",
    ]

    available_features = [col for col in profile_features if col in final_segments.columns]

    print_step("Aggregating segment-level averages...")
    profiles = (
        final_segments.groupby("Final_Segment")[available_features]
        .mean()
        .reset_index()
    )

    print_step("Adding segment size metrics...")
    segment_sizes = (
        final_segments.groupby("Final_Segment")
        .agg(
            Segment_Customers=("Customer_ID", "count"),
            Segment_Share_Pct=("Customer_ID", lambda x: len(x) / len(final_segments) * 100),
        )
        .reset_index()
    )

    profiles = segment_sizes.merge(profiles, on="Final_Segment", how="left")

    print()
    print_metric("Final Segments Profiled", f"{len(profiles):,}")
    print_metric("Profile Features", f"{len(available_features):,}")

    section_completed(11, "Create Visualizations")

    return profiles


def create_all_model_profiles(
    modeling_df: pd.DataFrame,
    assignment_tables: list[pd.DataFrame],
) -> pd.DataFrame:
    all_profiles = []

    for assignments in assignment_tables:
        for col in assignments.columns:
            if col == "Customer_ID":
                continue

            temp = modeling_df.merge(
                assignments[["Customer_ID", col]],
                on="Customer_ID",
                how="left",
            )

            profile = (
                temp.groupby(col)
                .agg(
                    Customers=("Customer_ID", "count"),
                    Avg_Revenue=("Sales_Total_Revenue_USD", "mean"),
                    Avg_Profit=("Sales_Total_Profit_USD", "mean"),
                    Avg_Value=("Total_Customer_Value_USD", "mean"),
                    Avg_Engagement=("Overall_Engagement_Score", "mean"),
                    Avg_Satisfaction=("Satisfaction_Score", "mean"),
                    Avg_Retention_Risk=("Retention_Risk_Score", "mean"),
                )
                .reset_index()
                .rename(columns={col: "Cluster_ID"})
            )

            profile["Model_Solution"] = col
            all_profiles.append(profile)

    return pd.concat(all_profiles, ignore_index=True)


# =============================================================================
# SECTION 12: CREATE VISUALIZATIONS
# =============================================================================
# Purpose:
# Generate clustering visuals for model comparison and final segment
# interpretation.
#
# Objective:
# Save interactive charts that support the executive dashboard and help explain
# the final segmentation solution.
# =============================================================================

def create_visualizations(
    feature_df: pd.DataFrame,
    final_segments: pd.DataFrame,
    profiles: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> None:
    print_section("SECTION 12: CREATE VISUALIZATIONS")

    print_purpose_objective(
        purpose="Generate model and segment visualizations.",
        objective="Create interactive visuals for PCA projection, model comparison, and final segment profiles.",
    )

    print_step("Running PCA projection...")
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_values = pca.fit_transform(feature_df.values)

    pca_df = pd.DataFrame(
        {
            "PC1": pca_values[:, 0],
            "PC2": pca_values[:, 1],
            "Final_Segment": final_segments["Final_Segment"].values,
            "Customer_ID": final_segments["Customer_ID"].values,
        }
    )

    fig_pca = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Final_Segment",
        hover_data=["Customer_ID"],
        title="PCA Projection of Final Customer Segments",
        labels={
            "PC1": f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}% variance)",
            "PC2": f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}% variance)",
        },
    )

    fig_pca.write_html(PCA_CLUSTER_FILE)

    print_step("Creating model comparison chart...")
    comparison_plot = comparison_df.copy()
    comparison_plot["Model_k"] = (
        comparison_plot["Model"]
        + " k="
        + comparison_plot["Number_of_Clusters"].astype(int).astype(str)
    )

    fig_comparison = px.bar(
        comparison_plot.sort_values("Model_Decision_Score"),
        x="Model_k",
        y="Model_Decision_Score",
        color="Model",
        title="Clustering Model Decision Score Comparison",
        labels={"Model_Decision_Score": "Decision Score"},
    )

    fig_comparison.write_html(MODEL_COMPARISON_CHART_FILE)

    print_step("Creating final segment profile heatmap...")
    heatmap_df = profiles.copy()
    numeric_cols = heatmap_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [
        col for col in numeric_cols
        if col not in ["Segment_Customers", "Segment_Share_Pct"]
    ]

    heatmap_matrix = heatmap_df.set_index("Final_Segment")[numeric_cols]

    if len(numeric_cols) > 0:
        heatmap_scaled = (
            heatmap_matrix - heatmap_matrix.mean()
        ) / heatmap_matrix.std().replace(0, 1)

        fig_heatmap = px.imshow(
            heatmap_scaled,
            title="Final Segment Profile Heatmap",
            labels=dict(color="Standardized Segment Profile"),
            aspect="auto",
        )

        fig_heatmap.write_html(SEGMENT_PROFILE_HEATMAP_FILE)

    print()
    print_metric("PCA Cluster Projection", project_path(PCA_CLUSTER_FILE))
    print_metric("Model Comparison Chart", project_path(MODEL_COMPARISON_CHART_FILE))
    print_metric("Segment Profile Heatmap", project_path(SEGMENT_PROFILE_HEATMAP_FILE))

    section_completed(12, "Save Clustering Outputs")


# =============================================================================
# SECTION 13: SAVE CLUSTERING OUTPUTS
# =============================================================================
# Purpose:
# Export clustering assignments, model comparison results, final segment
# assignments, and segment profiles.
#
# Objective:
# Produce clean downstream files for customer targeting and executive reporting.
# =============================================================================

def save_outputs(
    hierarchical_assignments: pd.DataFrame,
    kmeans_assignments: pd.DataFrame,
    pam_assignments: pd.DataFrame,
    comparison_df: pd.DataFrame,
    final_segments: pd.DataFrame,
    profiles: pd.DataFrame,
    all_profiles: pd.DataFrame,
) -> None:
    print_section("SECTION 13: SAVE CLUSTERING OUTPUTS")

    print_purpose_objective(
        purpose="Save all clustering model outputs.",
        objective="Create reusable outputs for customer targeting, visualization, and executive dashboard scripts.",
    )

    print_step("Saving hierarchical cluster assignments...")
    hierarchical_assignments.to_csv(HIERARCHICAL_ASSIGNMENTS_FILE, index=False)

    print_step("Saving K-Means cluster assignments...")
    kmeans_assignments.to_csv(KMEANS_ASSIGNMENTS_FILE, index=False)

    print_step("Saving PAM/K-Medoids cluster assignments...")
    pam_assignments.to_csv(PAM_ASSIGNMENTS_FILE, index=False)

    print_step("Saving model comparison table...")
    comparison_df.to_csv(MODEL_COMPARISON_FILE, index=False)

    print_step("Saving final customer segments...")
    final_segments.to_csv(FINAL_SEGMENTS_FILE, index=False)

    print_step("Saving final segment profiles...")
    profiles.to_csv(FINAL_PROFILES_FILE, index=False)

    print_step("Saving all model segment profiles...")
    all_profiles.to_csv(ALL_PROFILES_FILE, index=False)

    print()
    print_metric("Hierarchical Assignments", project_path(HIERARCHICAL_ASSIGNMENTS_FILE))
    print_metric("K-Means Assignments", project_path(KMEANS_ASSIGNMENTS_FILE))
    print_metric("PAM Assignments", project_path(PAM_ASSIGNMENTS_FILE))
    print_metric("Model Comparison", project_path(MODEL_COMPARISON_FILE))
    print_metric("Final Customer Segments", project_path(FINAL_SEGMENTS_FILE))
    print_metric("Final Segment Profiles", project_path(FINAL_PROFILES_FILE))
    print_metric("All Model Profiles", project_path(ALL_PROFILES_FILE))

    section_completed(13, "Customer Targeting Analysis")


# =============================================================================
# SECTION 14: MAIN EXECUTION
# =============================================================================
# Purpose:
# Execute the complete clustering modeling workflow.
#
# Objective:
# Train hierarchical, K-Means, and PAM/K-Medoids models, compare them, select
# the final customer segmentation model, and save outputs for targeting.
# =============================================================================

def main() -> None:
    print_section("CUSTOMER SEGMENTATION MODELING STARTED")

    print_purpose_objective(
        purpose="Train and compare customer segmentation clustering models.",
        objective="Select the best clustering solution using statistical quality, cluster balance, and diagnostic recommendations.",
    )

    print_metric("Workflow", "Clustering Models Started")

    modeling_df, scaled_df, scorecard_df = load_inputs()
    recommended_k, candidate_ks = determine_modeling_strategy(scorecard_df)
    customer_ids, feature_df, x_data = prepare_feature_matrix(scaled_df)

    hierarchical_assignments, hierarchical_records = run_hierarchical_clustering(
        customer_ids=customer_ids,
        x_data=x_data,
        candidate_ks=candidate_ks,
    )

    kmeans_assignments, kmeans_records = run_kmeans_clustering(
        customer_ids=customer_ids,
        x_data=x_data,
        candidate_ks=candidate_ks,
    )

    pam_assignments, pam_records = run_pam_clustering(
        customer_ids=customer_ids,
        x_data=x_data,
        candidate_ks=candidate_ks,
    )

    comparison_records = hierarchical_records + kmeans_records + pam_records

    comparison_df = compare_models(
        comparison_records=comparison_records,
        recommended_k=recommended_k,
    )

    final_segments, best_model, best_k, final_label_col = create_final_segments(
        modeling_df=modeling_df,
        hierarchical_assignments=hierarchical_assignments,
        kmeans_assignments=kmeans_assignments,
        pam_assignments=pam_assignments,
        comparison_df=comparison_df,
    )

    profiles = create_segment_profiles(final_segments)

    all_profiles = create_all_model_profiles(
        modeling_df=modeling_df,
        assignment_tables=[
            hierarchical_assignments,
            kmeans_assignments,
            pam_assignments,
        ],
    )

    create_visualizations(
        feature_df=feature_df,
        final_segments=final_segments,
        profiles=profiles,
        comparison_df=comparison_df,
    )

    save_outputs(
        hierarchical_assignments=hierarchical_assignments,
        kmeans_assignments=kmeans_assignments,
        pam_assignments=pam_assignments,
        comparison_df=comparison_df,
        final_segments=final_segments,
        profiles=profiles,
        all_profiles=all_profiles,
    )

    print("="*78)
    print_section("PROCESS COMPLETED")
    print("Customer segmentation modeling completed successfully.")
    print()
    print_metric("Status", "SUCCESS")
    print_metric("Selected Model", best_model)
    print_metric("Selected k", f"k={best_k}")
    print_metric("Final Segment Column", final_label_col)
    print_metric("Final Customer Segments", project_path(FINAL_SEGMENTS_FILE))
    print_metric("Next Script", "python src/04_customer_targeting.py")


if __name__ == "__main__":
    main()