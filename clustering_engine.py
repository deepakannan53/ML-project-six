import io
import os
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "data", "social_media_dataset.csv")


def smart_read_csv(csv_path):
    """Handles both semicolon-separated EU decimal CSVs and standard comma-separated CSVs."""
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        first_line = f.readline()
    if first_line.count(";") > first_line.count(","):
        df = pd.read_csv(csv_path, sep=";", decimal=",", encoding="utf-8-sig")
    else:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    return df


def load_and_preprocess_dataset(csv_path=DEFAULT_CSV):
    """
    Task 1 & Task 2:
    - Import dataset and identify behavioral/engagement attributes for unsupervised clustering.
    - Drop non-informative IDs/timestamps and existing label columns to keep clustering strictly unlabeled.
    - Impute missing values, handle outliers via IQR clipping, and apply Z-Score StandardScaler.
    """
    df_raw = smart_read_csv(csv_path)
    raw_rows, raw_cols = df_raw.shape
    missing_before = int(df_raw.isnull().sum().sum())

    # Remove completely empty trailing rows
    df_clean = df_raw.dropna(how="all").copy()

    # Check if this is the Social Media dataset
    social_cols = ["Comments", "Engagement Rate", "Hour", "Impressions", "Likes", "Reach", "Shares"]
    is_social_media = set(social_cols).issubset(df_clean.columns)

    if is_social_media:
        # Remove trailing corrupt row where numeric columns are NaN
        df_clean = df_clean.dropna(subset=["Likes", "Impressions", "Reach"]).reset_index(drop=True)
        selected_features = ["Likes", "Comments", "Shares", "Impressions", "Reach", "Engagement Rate", "Hour"]
        excluded_cols = [
            {"column": "User / Timestamp", "reason": "Unique post identifiers & timestamps (high cardinality, no cluster structure)"},
            {"column": "Category", "reason": "Excluded to guarantee strictly unlabeled unsupervised clustering"},
            {"column": "Day / Month / Week / Year", "reason": "Calendar index variables excluded in favor of circadian posting Hour"},
        ]
    else:
        # Generic fallback for any custom uploaded unlabeled dataset
        df_clean = df_clean.dropna(axis=1, how="all").reset_index(drop=True)
        numeric_cols = [
            c for c in df_clean.select_dtypes(include=[np.number]).columns
            if c.lower() not in ["id", "index", "target", "label", "class", "cluster"]
        ]
        selected_features = numeric_cols[:8]
        excluded_cols = [
            {"column": c, "reason": "Non-numeric, identifier, or ground-truth label excluded for unlabeled clustering"}
            for c in df_clean.columns if c not in selected_features
        ]

    # Coerce numeric & impute missing values with median
    X_df = pd.DataFrame()
    feature_audit = []
    for col in selected_features:
        s = pd.to_numeric(df_clean[col], errors="coerce")
        col_missing = int(s.isnull().sum())
        med_val = float(s.median())
        s = s.fillna(med_val)

        # Gentle winsorization (1st to 99th percentile) to stabilize EM Gaussian covariance matrices
        q01, q99 = float(s.quantile(0.01)), float(s.quantile(0.99))
        s_clipped = s.clip(lower=q01, upper=q99)
        X_df[col] = s_clipped

        feature_audit.append({
            "attribute": col,
            "mean": round(float(s_clipped.mean()), 2),
            "std": round(float(s_clipped.std()), 2),
            "min": round(float(s_clipped.min()), 2),
            "median": round(float(s_clipped.median()), 2),
            "max": round(float(s_clipped.max()), 2),
            "missing_imputed": col_missing,
        })

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df.values)

    # 2D PCA projection for cluster scatter visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_var = [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_]

    return df_clean, X_df, X_scaled, X_pca, scaler, pca, {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df_clean)),
        "raw_cols": int(raw_cols),
        "missing_before": missing_before,
        "selected_features": selected_features,
        "excluded_cols": excluded_cols,
        "feature_audit": feature_audit,
        "pca_variance": pca_var,
        "is_social_media": is_social_media,
    }


def run_clustering_analysis(csv_path=DEFAULT_CSV, n_clusters=4, covariance_type="full"):
    """
    Tasks 3, 4, 5, 6, 7:
    - Sweep K = 2..8 to compute Elbow Inertia & Silhouette curve for optimal K justification.
    - Fit K-Means Clustering (hard Euclidean Voronoi partitioning).
    - Fit Expectation-Maximization (EM) via Gaussian Mixture Models (soft probabilistic posteriors).
    - Compute cluster profiles, centroids, EM responsibilities, and validation metrics.
    """
    n_clusters = max(2, min(8, int(n_clusters)))
    if covariance_type not in ["full", "tied", "diag", "spherical"]:
        covariance_type = "full"

    df_clean, X_df, X_scaled, X_pca, scaler, pca, meta = load_and_preprocess_dataset(csv_path)
    features = meta["selected_features"]

    # 1. Elbow & Model Selection Sweep (K = 2 to 8)
    k_sweep = []
    for k in range(2, 9):
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=42)
        lbl_km = km_tmp.fit_predict(X_scaled)
        sil_km = float(silhouette_score(X_scaled, lbl_km))

        gmm_tmp = GaussianMixture(n_components=k, covariance_type=covariance_type, n_init=5, random_state=42)
        lbl_gmm = gmm_tmp.fit_predict(X_scaled)
        sil_gmm = float(silhouette_score(X_scaled, lbl_gmm)) if len(np.unique(lbl_gmm)) > 1 else 0.0

        k_sweep.append({
            "k": k,
            "kmeans_inertia": round(float(km_tmp.inertia_), 1),
            "kmeans_silhouette": round(sil_km, 4),
            "em_bic": round(float(gmm_tmp.bic(X_scaled)), 1),
            "em_aic": round(float(gmm_tmp.aic(X_scaled)), 1),
            "em_silhouette": round(sil_gmm, 4),
        })

    # 2. Task 3: Final K-Means Clustering Model
    kmeans = KMeans(n_clusters=n_clusters, n_init=15, max_iter=300, random_state=42)
    km_labels = kmeans.fit_predict(X_scaled)
    km_centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
    km_centers_pca = pca.transform(kmeans.cluster_centers_)

    km_sil = round(float(silhouette_score(X_scaled, km_labels)), 4)
    km_db = round(float(davies_bouldin_score(X_scaled, km_labels)), 4)
    km_ch = round(float(calinski_harabasz_score(X_scaled, km_labels)), 2)

    # 3. Task 5: Expectation Maximization (EM) via Gaussian Mixture Model
    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type=covariance_type,
        n_init=10,
        max_iter=300,
        random_state=42,
    )
    em_labels = gmm.fit_predict(X_scaled)
    em_probs = gmm.predict_proba(X_scaled)  # Posterior gamma(z_nk) responsibilities
    em_max_conf = np.max(em_probs, axis=1)
    em_means_orig = scaler.inverse_transform(gmm.means_)
    em_means_pca = pca.transform(gmm.means_)

    em_sil = round(float(silhouette_score(X_scaled, em_labels)), 4) if len(np.unique(em_labels)) > 1 else 0.0
    em_db = round(float(davies_bouldin_score(X_scaled, em_labels)), 4) if len(np.unique(em_labels)) > 1 else 0.0
    em_ch = round(float(calinski_harabasz_score(X_scaled, em_labels)), 2) if len(np.unique(em_labels)) > 1 else 0.0
    em_bic = round(float(gmm.bic(X_scaled)), 2)
    em_aic = round(float(gmm.aic(X_scaled)), 2)
    em_log_likelihood = round(float(gmm.score(X_scaled)), 4)

    # Agreement between K-Means & EM cluster partitions
    ari_agreement = round(float(adjusted_rand_score(km_labels, em_labels)), 4)

    # Build human-readable cluster profiles for K-Means and EM
    def build_cluster_profiles(labels, centers_orig, is_em=False):
        profiles = []
        total_n = len(labels)
        for cid in range(n_clusters):
            mask = (labels == cid)
            count = int(mask.sum())
            pct = round((count / total_n) * 100, 2) if total_n else 0.0
            centroid_dict = {
                feat: round(float(centers_orig[cid, f_i]), 2)
                for f_i, feat in enumerate(features)
            }
            # Dominant platform/post type if social media dataset
            top_platform = "-"
            top_post_type = "-"
            if meta["is_social_media"] and count > 0:
                top_platform = str(df_clean.loc[mask, "Platform"].mode()[0])
                top_post_type = str(df_clean.loc[mask, "Post Type"].mode()[0])

            # Auto-generate descriptive persona tag based on Engagement / Likes / Reach
            persona = f"Segment {cid + 1}"
            if meta["is_social_media"]:
                eng = centroid_dict.get("Engagement Rate", 0)
                imp = centroid_dict.get("Impressions", 0)
                likes = centroid_dict.get("Likes", 0)
                if eng >= 65:
                    persona = "Viral High-Engagement Creators"
                elif imp >= 6500 and likes >= 550:
                    persona = "High-Reach Broadcasters"
                elif imp < 4200 and likes < 420:
                    persona = "Low-Traction Niche Posts"
                else:
                    persona = "Steady Core Audience Posts"

            row = {
                "cluster_id": cid,
                "cluster_name": f"Cluster {cid} ({persona})",
                "persona": persona,
                "count": count,
                "share_pct": pct,
                "centroids": centroid_dict,
                "top_platform": top_platform,
                "top_post_type": top_post_type,
            }
            if is_em:
                row["mixing_weight_pi"] = round(float(gmm.weights_[cid]) * 100, 2)
                row["avg_posterior_conf"] = round(float(em_max_conf[mask].mean()) * 100, 2) if count > 0 else 0.0
            profiles.append(row)
        return profiles

    km_profiles = build_cluster_profiles(km_labels, km_centers_orig, is_em=False)
    em_profiles = build_cluster_profiles(em_labels, em_means_orig, is_em=True)

    # Scatter plot coordinates (PCA 2D + raw feature values for interactive axis switching)
    scatter_points = []
    for i in range(len(X_df)):
        pt = {
            "idx": i + 1,
            "pca1": round(float(X_pca[i, 0]), 3),
            "pca2": round(float(X_pca[i, 1]), 3),
            "km_cluster": int(km_labels[i]),
            "em_cluster": int(em_labels[i]),
            "em_confidence": round(float(em_max_conf[i]) * 100, 1),
            "label_info": f"{df_clean.loc[i, 'Platform']} | {df_clean.loc[i, 'Post Type']}" if meta["is_social_media"] else f"Instance #{i+1}",
        }
        for feat in features:
            pt[feat] = round(float(X_df.loc[i, feat]), 2)
        scatter_points.append(pt)

    km_centroids_2d = [
        {"cluster_id": c, "pca1": round(float(km_centers_pca[c, 0]), 3), "pca2": round(float(km_centers_pca[c, 1]), 3)}
        for c in range(n_clusters)
    ]
    em_centroids_2d = [
        {"cluster_id": c, "pca1": round(float(em_means_pca[c, 0]), 3), "pca2": round(float(em_means_pca[c, 1]), 3)}
        for c in range(n_clusters)
    ]

    # Sample EM posterior responsibility matrix (first 20 instances)
    em_posteriors_table = []
    for i in range(min(20, len(X_df))):
        probs_map = {f"C{c}_prob": round(float(em_probs[i, c]) * 100, 2) for c in range(n_clusters)}
        em_posteriors_table.append({
            "instance": i + 1,
            "descriptor": f"{df_clean.loc[i, 'User']} ({df_clean.loc[i, 'Platform']})" if meta["is_social_media"] else f"Row {i+1}",
            "km_assigned": f"Cluster {int(km_labels[i])}",
            "em_assigned": f"Cluster {int(em_labels[i])}",
            "max_conf": round(float(em_max_conf[i]) * 100, 2),
            "probs": probs_map,
        })

    # Platform x Cluster Cross-tab (for Social Media dataset)
    platform_breakdown = []
    if meta["is_social_media"]:
        for plat in sorted(df_clean["Platform"].dropna().unique().tolist()):
            sub_mask = (df_clean["Platform"] == plat)
            km_counts = [int((km_labels[sub_mask] == c).sum()) for c in range(n_clusters)]
            em_counts = [int((em_labels[sub_mask] == c).sum()) for c in range(n_clusters)]
            platform_breakdown.append({
                "platform": plat,
                "total": int(sub_mask.sum()),
                "km_counts": km_counts,
                "em_counts": em_counts,
            })

    return {
        "dataset_name": os.path.basename(csv_path),
        "params": {
            "n_clusters": n_clusters,
            "covariance_type": covariance_type,
        },
        "meta": meta,
        "metrics": {
            "kmeans": {
                "silhouette": km_sil,
                "davies_bouldin": km_db,
                "calinski_harabasz": km_ch,
                "inertia": round(float(kmeans.inertia_), 2),
                "iterations": int(kmeans.n_iter_),
            },
            "em_gmm": {
                "silhouette": em_sil,
                "davies_bouldin": em_db,
                "calinski_harabasz": em_ch,
                "bic": em_bic,
                "aic": em_aic,
                "avg_log_likelihood": em_log_likelihood,
                "converged": bool(gmm.converged_),
                "iterations": int(gmm.n_iter_),
            },
            "ari_agreement": ari_agreement,
        },
        "k_sweep": k_sweep,
        "km_profiles": km_profiles,
        "em_profiles": em_profiles,
        "scatter_points": scatter_points,
        "km_centroids_2d": km_centroids_2d,
        "em_centroids_2d": em_centroids_2d,
        "em_posteriors_table": em_posteriors_table,
        "platform_breakdown": platform_breakdown,
    }


def generate_clustering_excel_report(state_data):
    """Exports a multi-sheet styled Excel Workbook (.xlsx) with K-Means & EM results."""
    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="111111", end_color="111111", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="111111")
    regular_font = Font(name="Calibri", size=11, color="222222")
    thin_border = Border(
        left=Side(style="thin", color="D4D4D8"),
        right=Side(style="thin", color="D4D4D8"),
        top=Side(style="thin", color="D4D4D8"),
        bottom=Side(style="thin", color="D4D4D8"),
    )

    features = state_data["meta"]["selected_features"]

    # Sheet 1: Model Comparison & Metrics
    ws1 = wb.active
    ws1.title = "Model Comparison"
    ws1["A1"] = "K-MEANS VS. EXPECTATION MAXIMIZATION (EM / GMM) CLUSTERING REPORT"
    ws1["A1"].font = title_font
    ws1["A2"] = f"Dataset: {state_data['dataset_name']} | Instances: {state_data['meta']['clean_rows']} | K = {state_data['params']['n_clusters']} | Covariance: {state_data['params']['covariance_type']}"

    m_headers = ["Evaluation Metric", "K-Means Clustering (Hard)", "EM / Gaussian Mixture Model (Soft)"]
    for c_i, h in enumerate(m_headers, start=1):
        cell = ws1.cell(row=4, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border

    km_m = state_data["metrics"]["kmeans"]
    em_m = state_data["metrics"]["em_gmm"]
    comp_rows = [
        ("Silhouette Score (Higher is Better)", km_m["silhouette"], em_m["silhouette"]),
        ("Davies-Bouldin Index (Lower is Better)", km_m["davies_bouldin"], em_m["davies_bouldin"]),
        ("Calinski-Harabasz Index (Higher is Better)", km_m["calinski_harabasz"], em_m["calinski_harabasz"]),
        ("Objective / Criterion", f"Inertia = {km_m['inertia']}", f"BIC = {em_m['bic']} | AIC = {em_m['aic']}"),
        ("Convergence Iterations", km_m["iterations"], em_m["iterations"]),
        ("Adjusted Rand Index (K-Means vs EM Agreement)", state_data["metrics"]["ari_agreement"], state_data["metrics"]["ari_agreement"]),
    ]
    for r_i, row_vals in enumerate(comp_rows, start=5):
        for c_i, val in enumerate(row_vals, start=1):
            cell = ws1.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 2: K-Means Cluster Centroids
    ws2 = wb.create_sheet("K-Means Clusters")
    ws2["A1"] = "K-MEANS CLUSTER CENTROIDS & SEGMENT PROFILES"
    ws2["A1"].font = title_font
    km_headers = ["Cluster", "Persona", "Count", "Share (%)"] + features
    for c_i, h in enumerate(km_headers, start=1):
        cell = ws2.cell(row=3, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border
    for r_i, prof in enumerate(state_data["km_profiles"], start=4):
        vals = [f"Cluster {prof['cluster_id']}", prof["persona"], prof["count"], prof["share_pct"]] + [
            prof["centroids"][f] for f in features
        ]
        for c_i, val in enumerate(vals, start=1):
            cell = ws2.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 3: EM (GMM) Gaussian Component Means & Mixing Weights
    ws3 = wb.create_sheet("EM (GMM) Clusters")
    ws3["A1"] = "EXPECTATION MAXIMIZATION (GMM) COMPONENT MEANS & MIXING WEIGHTS"
    ws3["A1"].font = title_font
    em_headers = ["Component", "Persona", "Count", "Share (%)", "Mixing Weight pi (%)", "Avg Posterior Conf (%)"] + features
    for c_i, h in enumerate(em_headers, start=1):
        cell = ws3.cell(row=3, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border
    for r_i, prof in enumerate(state_data["em_profiles"], start=4):
        vals = [
            f"Component {prof['cluster_id']}",
            prof["persona"],
            prof["count"],
            prof["share_pct"],
            prof["mixing_weight_pi"],
            prof["avg_posterior_conf"],
        ] + [prof["centroids"][f] for f in features]
        for c_i, val in enumerate(vals, start=1):
            cell = ws3.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 4: Instance Cluster Assignments
    ws4 = wb.create_sheet("Clustered Instances")
    inst_headers = ["Instance #", "Descriptor", "K-Means Cluster", "EM (GMM) Cluster", "EM Max Posterior (%)"] + features
    for c_i, h in enumerate(inst_headers, start=1):
        cell = ws4.cell(row=1, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border
    for r_i, pt in enumerate(state_data["scatter_points"], start=2):
        vals = [pt["idx"], pt["label_info"], f"Cluster {pt['km_cluster']}", f"Cluster {pt['em_cluster']}", pt["em_confidence"]] + [
            pt[f] for f in features
        ]
        for c_i, val in enumerate(vals, start=1):
            cell = ws4.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    for ws in [ws1, ws2, ws3, ws4]:
        for col in ws.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=12)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 38)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf
