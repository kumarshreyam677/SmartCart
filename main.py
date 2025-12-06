from pathlib import Path
from src.clustering import (
    assign_business_personas,
    compare_algorithms,
    compute_pca_projection,
    evaluate_k_range,
)
from src.preprocessing import (
    clean_data,
    engineer_features,
    load_data,
    normalize_features,
)
from src.visualization import (
    plot_cohort_profiles,
    plot_eda_overview,
    plot_k_selection,
    plot_pca_clusters,
)

RAW_DATA_PATH = Path("data/raw/smartcart_customers.csv")
OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"


def run_pipeline(n_clusters: int = 4) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(str(RAW_DATA_PATH))
    clean_df = clean_data(raw_df)
    feat_df = engineer_features(clean_df)
    X_scaled, _ = normalize_features(feat_df)

    print(f"Loaded {len(raw_df)} rows -> Retained {len(feat_df)} cleaned customer records.")

    plot_eda_overview(feat_df, FIG_DIR / "01_eda_overview.png")

    k_metrics = evaluate_k_range(X_scaled, k_range=range(2, 10))
    k_metrics.to_csv(OUTPUT_DIR / "k_selection_metrics.csv", index=False)
    plot_k_selection(k_metrics, FIG_DIR / "02_k_selection_metrics.png")

    comparison_df, labels_dict = compare_algorithms(X_scaled, n_clusters=n_clusters)
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\n--- Algorithm Comparison ---")
    print(comparison_df.to_string(index=False))

    feat_df["Cluster"] = labels_dict["KMeans"]
    segmented_df, persona_map, profile_df = assign_business_personas(feat_df)

    segmented_df.to_csv(OUTPUT_DIR / "segmented_customers.csv", index=False)
    profile_df.to_csv(OUTPUT_DIR / "cluster_profiles.csv")

    print("\n--- Customer Cohort Profiles ---")
    print(profile_df.round(2).to_string())

    coords, explained_var = compute_pca_projection(X_scaled)
    plot_pca_clusters(
        coords,
        segmented_df["Cluster"].to_numpy(),
        persona_map,
        explained_var,
        FIG_DIR / "03_pca_clusters.png",
    )
    plot_cohort_profiles(profile_df, FIG_DIR / "04_cohort_profiles.png")
    print(f"\nArtifacts saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run_pipeline(n_clusters=4)
