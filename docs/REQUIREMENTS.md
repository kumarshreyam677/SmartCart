# SmartCart Clustering System — Requirement Analysis & System Specification

## 1. Business Problem & Objectives
SmartCart is a multi-country e-commerce platform holding 2,240 customer records across 22 demographic, spending, purchase-channel, website-activity, recency, and feedback attributes. Because all customers currently receive identical generic campaigns, SmartCart experiences inefficient marketing spend, missed retention opportunities for high-value accounts, and delayed identification of churn-prone users.

### Core Objectives
1. Replace generic campaigns with unsupervised customer segmentation grounded in purchasing behavior, engagement, and loyalty indicators.
2. Isolate high-value cohorts for targeted loyalty and retention programs.
3. Flag churn-prone and complaint-sensitive accounts early for proactive win-back outreach.
4. Deliver reproducible metrics, visualizations, and stakeholder-ready cohort playbooks.

## 2. Data & Schema Requirements (2,240 Records x 22 Attributes)
- **Demographics:** `ID`, `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome`, `Dt_Customer`
- **Multi-Category Spending:** `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds`
- **Purchase Frequency & Web Activity:** `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`
- **Feedback, Recency & Response:** `Recency`, `Complain`, `Response` (held out from unsupervised training to avoid leakage; used for post-hoc cohort analysis)

## 3. Functional Requirements
- **FR-1 Data Cleaning:** Deduplicate on `ID`, normalize column headers, filter implausible age/income outliers, impute missing `Income` via education-group medians, and collapse noisy marital labels.
- **FR-2 Exploratory Data Analysis:** Generate Matplotlib visualizations for income, total spend, category spend breakdown, and feature correlations.
- **FR-3 Feature Engineering & Scaling:** Engineer demographic, monetary, channel, and recency features; apply `log1p` to right-skewed spend/income variables followed by z-score standardization.
- **FR-4 Unsupervised Modeling & Benchmarking:** Evaluate K-Means across k in [2, 9] (Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz) and benchmark K-Means, Agglomerative (Ward), Gaussian Mixture Models, and DBSCAN.
- **FR-5 Persona Mapping & Visual Reporting:** Deterministically map cluster IDs to actionable cohorts (High-Value Loyalists, Mid-Tier Potential Loyalists, Budget / Deal-Seekers, Churn-Prone / At-Risk) and export PCA projections, cohort profiles, and CSV deliverables.
- **FR-6 Automated Verification:** Enforce data cleaning, normalization, and persona invariants through `pytest`.

## 4. Non-Functional Requirements
- **Stack:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, `pytest`.
- **Reproducibility:** Fixed `random_state=42` across clustering, PCA, and test fixtures.
- **Modularity:** Clear separation across preprocessing, clustering, visualization, orchestration, and tests.
