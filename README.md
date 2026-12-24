# SmartCart Customer Segmentation

An unsupervised machine learning project that segments retail customers into actionable personas using **PCA** and **K-Means Clustering (`k = 3`)**.

## Overview
Using customer demographics, household composition, and purchasing behaviour from the SmartCart dataset (`smartcart_customers.csv`), this project builds an end-to-end clustering pipeline to identify distinct customer groups and inform targeted marketing strategies.

## Workflow
1. **Data Cleaning & Preprocessing**
   - Imputed missing `Income` values using median imputation.
   - Removed extreme outliers (`Age >= 90` and `Income >= 600,000`).
2. **Feature Engineering**
   - Engineered `Age`, `Total_Spending`, `Total_Children`, and simplified categorical features (`Education`, `Living_With`).
3. **Encoding & Scaling**
   - Applied `OneHotEncoder` to categorical features and `StandardScaler` to numerical features.
4. **Dimensionality Reduction**
   - Reduced feature space to 3 principal components using **PCA** for clustering and 3D visualisation.
5. **Clustering & Validation**
   - Evaluated `k = 1` to `10` using the **Elbow Method (WCSS)** and **Silhouette Score**.
   - Selected **`k = 3`**, where both the elbow bend and a strong Silhouette Score (~0.37) aligned cleanly before dropping sharply at `k = 4`.

## Customer Personas (`k = 3`)

| Segment | Customers | Avg. Income | Avg. Spending | Avg. Children | Campaign Response |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **High-Value VIPs** *(Cluster 1)* | 669 | 75.2k | 1,288 | 0.28 | 25% |
| **Mid-Tier Families** *(Cluster 0)* | 565 | 55.3k | 707 | 1.29 | 16% |
| **Budget Families** *(Cluster 2)* | 1,002 | 34.5k | 93 | 1.20 | 8% |

### Business Recommendations
- **High-Value VIPs:** Highest income, highest spending, and strongest campaign engagement. Prioritise for premium product launches, loyalty perks, and exclusive offers.
- **Mid-Tier Families:** Moderate income, solid spending, and the highest number of children. Target with family bundles, bulk discounts, and mid-range upsells.
- **Budget Families:** Largest segment with low spending and low campaign response. Focus on essential discounts and low-cost promotions rather than high-spend ad campaigns.

## Visualisations

### 3D PCA Clusters
![3D PCA Clusters](images/pca_clusters_3d.png)

### Cluster Comparison (Income, Spending & Children)
![Cluster Comparison](images/cluster_comparison.png)

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Kneed

## Project Structure
```text
├── images/
│   ├── pca_clusters_3d.png       # 3D PCA cluster visualisation
│   └── cluster_comparison.png    # Feature comparison across clusters
├── Smart_Cart_Clustering.ipynb   # EDA, preprocessing, PCA, K-Means & profiling
├── smartcart_segmented.csv       # Final dataset with Cluster & Segment labels
├── requirements.txt              # Project dependencies
└── README.md