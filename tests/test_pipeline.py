import numpy as np
import pandas as pd
import pytest

from src.clustering import assign_business_personas, compare_algorithms
from src.preprocessing import (
    CLUSTERING_FEATURES,
    clean_data,
    engineer_features,
    normalize_features,
)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Synthetic fixture mirroring the 22-column SmartCart schema with edge cases."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "Year_Birth": rng.integers(1955, 1998, size=n),
            "Education": rng.choice(["Graduation", "PhD", "Master", "Basic"], size=n),
            "Marital_Status": rng.choice(["Married", "Single", "Together", "YOLO"], size=n),
            "Income": rng.uniform(20_000, 95_000, size=n),
            "Kidhome": rng.integers(0, 3, size=n),
            "Teenhome": rng.integers(0, 2, size=n),
            "Dt_Customer": pd.date_range("2013-01-01", periods=n, freq="5D").strftime("%d-%m-%Y"),
            "MntWines": rng.integers(0, 900, size=n),
            "MntFruits": rng.integers(0, 150, size=n),
            "MntMeatProducts": rng.integers(0, 700, size=n),
            "MntFishProducts": rng.integers(0, 180, size=n),
            "MntSweetProducts": rng.integers(0, 150, size=n),
            "MntGoldProds": rng.integers(0, 200, size=n),
            "NumDealsPurchases": rng.integers(0, 8, size=n),
            "NumWebPurchases": rng.integers(0, 10, size=n),
            "NumCatalogPurchases": rng.integers(0, 8, size=n),
            "NumStorePurchases": rng.integers(1, 12, size=n),
            "NumWebVisitsMonth": rng.integers(1, 12, size=n),
            "Recency": rng.integers(0, 100, size=n),
            "Complain": rng.choice([0, 1], p=[0.95, 0.05], size=n),
            "Response": rng.choice([0, 1], p=[0.85, 0.15], size=n),
        }
    )
    df.loc[0, "Income"] = np.nan
    df.loc[1, "Income"] = 666_666.0
    df.loc[2, "Year_Birth"] = 1893
    return df


def test_cleaning_removes_outliers_and_nulls(sample_raw_df):
    cleaned = clean_data(sample_raw_df)
    assert len(cleaned) == len(sample_raw_df) - 2
    assert cleaned["Income"].isna().sum() == 0
    assert cleaned["Age"].between(18, 90).all()
    assert set(cleaned["Marital_Status_Clean"]).issubset({"Partnered", "Single"})


def test_normalization_invariants(sample_raw_df):
    feat = engineer_features(clean_data(sample_raw_df))
    X_scaled, _ = normalize_features(feat)
    assert list(X_scaled.columns) == CLUSTERING_FEATURES
    assert np.allclose(X_scaled.mean().to_numpy(), 0.0, atol=1e-6)
    assert np.allclose(X_scaled.std(ddof=0).to_numpy(), 1.0, atol=1e-6)


def test_clustering_and_persona_mapping(sample_raw_df):
    feat = engineer_features(clean_data(sample_raw_df))
    X_scaled, _ = normalize_features(feat)
    comp_df, labels_dict = compare_algorithms(X_scaled, n_clusters=4)

    assert "KMeans" in comp_df["Algorithm"].values
    feat["Cluster"] = labels_dict["KMeans"]
    labeled_df, persona_map, profile_df = assign_business_personas(feat)

    assert len(persona_map) == 4
    assert "High-Value Loyalists" in labeled_df["Persona"].values
    assert "Churn-Prone / At-Risk" in labeled_df["Persona"].values
    assert pytest.approx(profile_df["Share_Pct"].sum(), abs=0.2) == 100.0
