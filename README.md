# Question 3: K-Means Clustering & Expectation Maximization (EM / GMM)

## Quick Start (Windows)
1. Double-click `run_project.bat`.
2. Dependencies (`flask`, `pandas`, `numpy`, `scikit-learn`, `openpyxl`) install automatically.
3. Your browser opens `http://127.0.0.1:5000` with the interactive Nothing OS-inspired Light/Dark clustering dashboard.

## Tasks Covered
1. **Attribute Identification:** Selects 7 behavioral/engagement metrics (`Likes`, `Comments`, `Shares`, `Impressions`, `Reach`, `Engagement Rate`, `Hour`) while excluding IDs and category labels so clustering remains strictly unlabeled.
2. **Preprocessing:** Handles semicolon/comma decimal formatting, imputes missing values, winsorizes extreme 1% tails, and applies Z-Score `StandardScaler`.
3. **K-Means Clustering:** Generates hard Voronoi clusters with `k-means++` initialization and computes cluster centroids and personas.
4. **K-Means Visualization:** Interactive 2D PCA & feature-space scatter plots with centroid markers, Pie charts, and Elbow/Silhouette sweep curves.
5. **Expectation Maximization (EM):** Fits a multivariate Gaussian Mixture Model (GMM) with configurable covariance matrices (`full`, `tied`, `diag`, `spherical`).
6. **EM Visualization:** Elliptical Gaussian component scatter plots, BIC/AIC curves, and soft posterior responsibility tables.
7. **Presented Outputs:** Side-by-side Silhouette, Davies-Bouldin, Calinski-Harabasz, and ARI comparison tables plus downloadable `.xlsx` and `.html` reports.
