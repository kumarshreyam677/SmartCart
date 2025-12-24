# SmartCart Clustering System

Unsupervised customer segmentation system built with **Python, Pandas, NumPy, Scikit-learn, and Matplotlib** to analyze **2,240 e-commerce customer records across 22 attributes** and replace generic marketing campaigns with targeted retention and churn-prevention strategies.

## Overview
- **Records Analyzed:** 2,240 raw records -> **2,236 cleaned customer profiles** (after removing extreme age/income anomalies and imputing missing incomes by education-level median)
- **Feature Engineering:** Multi-category spend totals (`Total_Spend`, `Wine_Meat_Share`), omnichannel purchase frequency (`Total_Purchases`, `Avg_Spend_Per_Purchase`, `Deal_Purchase_Ratio`, `Web_Conversion_Proxy`), household structure (`Household_Size`, `Is_Parent`), tenure (`Customer_Tenure_Days`), and `Recency`
- **Preprocessing:** `log1p` transformation on skewed monetary features followed by z-score standardization (`StandardScaler`)
- **Validation & Testing:** Automated `pytest` suite (`tests/test_pipeline.py`) verifying outlier filtering, zero-null invariants, standardization moments (mean ~ 0, std ~ 1), and deterministic persona assignment

## Project Architecture
```text
SmartCart/
├── data/raw/smartcart_customers.csv
├── docs/REQUIREMENTS.md
├── outputs/
│   ├── figures/
│   │   ├── 01_eda_overview.png
│   │   ├── 02_k_selection_metrics.png
│   │   ├── 03_pca_clusters.png
│   │   └── 04_cohort_profiles.png
│   ├── cluster_profiles.csv
│   ├── k_selection_metrics.csv
│   ├── model_comparison.csv
│   └── segmented_customers.csv
├── src/
│   ├── preprocessing.py
│   ├── clustering.py
│   └── visualization.py
├── tests/test_pipeline.py
├── main.py
└── requirements.txt
```

## Model Comparison (k = 4)
| Algorithm | Clusters_Found | Noise_Points | Silhouette_Score | Davies_Bouldin_Index | Calinski_Harabasz |
| --- | --- | --- | --- | --- | --- |
| KMeans | 4 | 0 | 0.2333 | 1.646 | 973.78 |
| Agglomerative_Ward | 4 | 0 | 0.2332 | 1.6465 | 973.48 |
| GaussianMixture | 4 | 0 | 0.2332 | 1.6463 | 973.32 |
| DBSCAN | 1 | 28 | N/A | N/A | N/A |

## Customer Cohort Profiles (K-Means)
| Persona | Customer_Count | Share_Pct | Income | Total_Spend | Total_Purchases | Recency | Deal_Purchase_Ratio | NumWebVisitsMonth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Budget / Deal-Seekers | 592 | 26.48 | 33,504.67 | 152.92 | 6.0574 | 32.32 | 0.5166 | 8 |
| Mid-Tier Potential Loyalists | 635 | 28.40 | 56,436.60 | 788.31 | 14.54 | 33.54 | 0.1444 | 3.948 |
| High-Value Loyalists | 547 | 24.46 | 76,389.45 | 2,006.92 | 24.46 | 22.73 | 0.0401 | 2.0293 |
| Churn-Prone / At-Risk | 462 | 20.66 | 38,566.38 | 150.02 | 3.5 | 84.53 | 0.2272 | 5.4372 |

## Actionable Marketing Playbook

| Customer Cohort | Behavioral Signature | Recommended Strategy |
| :--- | :--- | :--- |
| **High-Value Loyalists** | Highest household income and multi-category spend, low deal dependency | Early-access VIP loyalty perks, curated wine/meat bundles, concierge retention |
| **Mid-Tier Potential Loyalists** | Steady omnichannel spend and balanced purchase frequency | Cross-category recommendations and tiered spend-threshold rewards |
| **Budget / Deal-Seekers** | Higher deal ratio, larger households, frequent website visits | Flash sales, family value packs, coupon-triggered email campaigns |
| **Churn-Prone / At-Risk** | Elevated recency (days since last purchase) and low spend velocity | Automated win-back offers, complaint follow-ups, friction-free reactivation promos |

## Key Visualizations

### Exploratory Data Analysis
![EDA Overview](outputs/figures/01_eda_overview.png)

### Cluster Count Selection (Elbow & Silhouette)
![K Selection Metrics](outputs/figures/02_k_selection_metrics.png)

### 2D PCA Cluster Projection
![PCA Customer Clusters](outputs/figures/03_pca_clusters.png)

### Normalized Cohort Profiles
![Cohort Behavioral Profiles](outputs/figures/04_cohort_profiles.png)

## AI-Assisted Prototyping & Code Review Notes
Prototyping was accelerated with **GitHub Copilot** while enforcing manual engineering review and automated testing:
- Replaced naive global mean imputation for `Income` with education-stratified median imputation to avoid skew from extreme income outliers.
- Fixed customer `Age` derivation to anchor against `Dt_Customer.max()` rather than the current calendar year so historical birth years stay accurate.
- Added `np.log1p` scaling before `StandardScaler` on heavy-tailed spend distributions and enforced zero-division guards across engineered behavioral ratios.
- Built deterministic business-persona mapping and `tests/test_pipeline.py` to guarantee reproducible cluster labels and mathematical scaling invariants.

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python main.py
```
