import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture


def evaluate_k_range(
    X_scaled: pd.DataFrame, k_range=range(2, 10), random_state: int = 42
) -> pd.DataFrame:
    """Compute Elbow (Inertia), Silhouette, Davies-Bouldin, and Calinski-Harabasz across k."""
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        records.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X_scaled, labels),
                "davies_bouldin": davies_bouldin_score(X_scaled, labels),
                "calinski_harabasz": calinski_harabasz_score(X_scaled, labels),
            }
        )
    return pd.DataFrame(records)


def compare_algorithms(
    X_scaled: pd.DataFrame, n_clusters: int = 4, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Benchmark K-Means, Agglomerative (Ward), GMM, and DBSCAN."""
    models = {
        "KMeans": KMeans(
            n_clusters=n_clusters, init="k-means++", n_init=20, random_state=random_state
        ),
        "Agglomerative_Ward": AgglomerativeClustering(
            n_clusters=n_clusters, linkage="ward"
        ),
        "GaussianMixture": GaussianMixture(
            n_components=n_clusters, covariance_type="full", random_state=random_state
        ),
        "DBSCAN": DBSCAN(eps=2.0, min_samples=10),
    }

    results = []
    all_labels = {}

    for name, model in models.items():
        labels = model.fit_predict(X_scaled)
        all_labels[name] = labels

        mask = labels != -1
        unique_clusters = set(labels[mask])

        if len(unique_clusters) >= 2:
            sil = silhouette_score(X_scaled[mask], labels[mask])
            dbi = davies_bouldin_score(X_scaled[mask], labels[mask])
            chi = calinski_harabasz_score(X_scaled[mask], labels[mask])
        else:
            sil, dbi, chi = np.nan, np.nan, np.nan

        results.append(
            {
                "Algorithm": name,
                "Clusters_Found": len(unique_clusters),
                "Noise_Points": int((labels == -1).sum()),
                "Silhouette_Score": round(sil, 4) if pd.notna(sil) else np.nan,
                "Davies_Bouldin_Index": round(dbi, 4) if pd.notna(dbi) else np.nan,
                "Calinski_Harabasz": round(chi, 2) if pd.notna(chi) else np.nan,
            }
        )

    return pd.DataFrame(results), all_labels


def assign_business_personas(
    df: pd.DataFrame, cluster_col: str = "Cluster"
) -> tuple[pd.DataFrame, dict[int, str], pd.DataFrame]:
    """Deterministically map numeric cluster IDs to actionable marketing personas."""
    summary_cols = [
        "Income",
        "Total_Spend",
        "Total_Purchases",
        "Recency",
        "Deal_Purchase_Ratio",
        "NumWebVisitsMonth",
        "Complain",
    ]
    if "Response" in df.columns:
        summary_cols.append("Response")

    profile = df.groupby(cluster_col)[summary_cols].mean()
    profile["Customer_Count"] = df.groupby(cluster_col).size()
    profile["Share_Pct"] = (profile["Customer_Count"] / len(df) * 100).round(2)

    remaining = list(profile.index)
    persona_map: dict[int, str] = {}

    if len(remaining) == 4:
        vip = profile.loc[remaining, "Total_Spend"].idxmax()
        persona_map[vip] = "High-Value Loyalists"
        remaining.remove(vip)

        rec_rank = profile.loc[remaining, "Recency"].rank(ascending=True)
        spend_rank = profile.loc[remaining, "Total_Spend"].rank(ascending=False)
        churn = (rec_rank + spend_rank).idxmax()
        persona_map[churn] = "Churn-Prone / At-Risk"
        remaining.remove(churn)

        mid = profile.loc[remaining, "Total_Spend"].idxmax()
        persona_map[mid] = "Mid-Tier Potential Loyalists"
        remaining.remove(mid)

        budget = remaining[0]
        persona_map[budget] = "Budget / Deal-Seekers"
    else:
        for cid in remaining:
            persona_map[cid] = f"Segment {cid}"

    labeled_df = df.copy()
    labeled_df["Persona"] = labeled_df[cluster_col].map(persona_map)
    profile["Persona"] = profile.index.map(persona_map)

    return labeled_df, persona_map, profile.set_index("Persona")


def compute_pca_projection(
    X_scaled: pd.DataFrame, n_components: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Project scaled features into 2D space for cluster visualization."""
    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(X_scaled)
    return coords, pca.explained_variance_ratio_
