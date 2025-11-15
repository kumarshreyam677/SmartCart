import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SPEND_COLS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]

FREQ_COLS = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
]

CLUSTERING_FEATURES = [
    "Age",
    "Education_Level",
    "Income",
    "Household_Size",
    "Customer_Tenure_Days",
    "Total_Spend",
    "Total_Purchases",
    "Avg_Spend_Per_Purchase",
    "Deal_Purchase_Ratio",
    "NumWebVisitsMonth",
    "Recency",
]

LOG_TRANSFORM_COLS = [
    "Income",
    "Total_Spend",
    "Avg_Spend_Per_Purchase",
]


def load_data(filepath: str) -> pd.DataFrame:
    """Load SmartCart dataset with automatic delimiter detection and header cleanup."""
    df = pd.read_csv(filepath, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [col.replace(" ", "").strip() for col in df.columns]
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, inconsistent categories, and extreme outliers."""
    cleaned = df.copy().drop_duplicates(subset=["ID"])

    cleaned["Dt_Customer"] = pd.to_datetime(
        cleaned["Dt_Customer"], dayfirst=True, format="mixed", errors="coerce"
    )

    ref_date = cleaned["Dt_Customer"].max()
    ref_year = ref_date.year + 1 if pd.notna(ref_date) else 2015
    cleaned["Age"] = ref_year - cleaned["Year_Birth"]

    # Remove implausible demographic and income anomalies
    cleaned = cleaned[(cleaned["Age"] >= 18) & (cleaned["Age"] <= 90)]
    cleaned = cleaned[(cleaned["Income"].isna()) | (cleaned["Income"] < 200_000)]

    # Impute missing Income using education-group median with global median fallback
    edu_medians = cleaned.groupby("Education")["Income"].transform("median")
    cleaned["Income"] = cleaned["Income"].fillna(edu_medians)
    cleaned["Income"] = cleaned["Income"].fillna(cleaned["Income"].median())

    marital_map = {
        "Married": "Partnered",
        "Together": "Partnered",
        "Single": "Single",
        "Divorced": "Single",
        "Widow": "Single",
        "Alone": "Single",
        "Absurd": "Single",
        "YOLO": "Single",
    }
    cleaned["Marital_Status_Clean"] = (
        cleaned["Marital_Status"].map(marital_map).fillna("Single")
    )

    edu_map = {
        "Basic": 0,
        "2n Cycle": 1,
        "Graduation": 2,
        "Master": 3,
        "PhD": 4,
    }
    cleaned["Education_Level"] = cleaned["Education"].map(edu_map).fillna(2).astype(int)

    return cleaned.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create demographic, spending, frequency, engagement, and recency features."""
    feat = df.copy()

    # Multi-category spending
    feat["Total_Spend"] = feat[SPEND_COLS].sum(axis=1)
    feat["Wine_Meat_Share"] = (
        feat["MntWines"] + feat["MntMeatProducts"]
    ) / np.maximum(feat["Total_Spend"], 1)

    # Purchase frequency & channel ratios
    feat["Total_Purchases"] = feat[FREQ_COLS].sum(axis=1)
    feat["Avg_Spend_Per_Purchase"] = feat["Total_Spend"] / np.maximum(
        feat["Total_Purchases"], 1
    )
    feat["Deal_Purchase_Ratio"] = feat["NumDealsPurchases"] / np.maximum(
        feat["Total_Purchases"] + feat["NumDealsPurchases"], 1
    )
    feat["Web_Conversion_Proxy"] = feat["NumWebPurchases"] / np.maximum(
        feat["NumWebVisitsMonth"], 1
    )

    # Household & tenure indicators
    feat["Total_Children"] = feat["Kidhome"] + feat["Teenhome"]
    feat["Is_Parent"] = (feat["Total_Children"] > 0).astype(int)
    adults = feat["Marital_Status_Clean"].map({"Partnered": 2, "Single": 1})
    feat["Household_Size"] = adults + feat["Total_Children"]

    ref_date = feat["Dt_Customer"].max()
    feat["Customer_Tenure_Days"] = (ref_date - feat["Dt_Customer"]).dt.days.fillna(0)

    return feat


def normalize_features(
    df: pd.DataFrame, feature_cols: list[str] = CLUSTERING_FEATURES
) -> tuple[pd.DataFrame, StandardScaler]:
    """Log-transform right-skewed monetary features and apply z-score standardization."""
    X = df[feature_cols].copy()

    for col in LOG_TRANSFORM_COLS:
        if col in X.columns:
            X[col] = np.log1p(np.maximum(X[col], 0))

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=feature_cols, index=df.index
    )
    return X_scaled, scaler
