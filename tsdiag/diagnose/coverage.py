"""Coverage analysis: compare synthetic vs. real data distributions."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from tsdiag.diagnose.features import catch22_features


def coverage_report(
    synthetic_data: np.ndarray,
    reference_data: np.ndarray,
    out_path: str = "coverage_report.md",
) -> Dict:
    """Compute coverage metrics comparing synthetic and real distributions.

    Parameters
    ----------
    synthetic_data : np.ndarray, shape (n_syn, T, C)
        Synthetic time series.
    reference_data : np.ndarray, shape (n_ref, T, C)
        Reference (real) time series.
    out_path : str
        Path for the markdown report.

    Returns
    -------
    dict
        Coverage metrics dictionary containing:

        * ``'discriminator_auc'``: AUC of a logistic-regression classifier
          trained to distinguish real vs. synthetic.
        * ``'kde_overlap'``: mean KDE overlap ratio across catch22 features.
        * ``'hull_coverage'``: fraction of reference PCA points inside the
          synthetic convex hull (2D PCA projection).
        * ``'n_syn'``, ``'n_ref'``: sample counts.
        * ``'feature_names'``: names of the 22 catch22 features.

    Notes
    -----
    Figures are saved to a ``figures/`` subdirectory relative to ``out_path``.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
    except ImportError as e:
        raise ImportError(
            "scikit-learn is required for coverage_report. "
            "Install with: pip install scikit-learn"
        ) from e

    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for coverage_report. "
            "Install with: pip install matplotlib"
        ) from e

    n_syn = synthetic_data.shape[0]
    n_ref = reference_data.shape[0]

    # -----------------------------------------------------------------------
    # 1. Extract catch22 features
    # -----------------------------------------------------------------------
    feats_syn_raw = catch22_features(synthetic_data)   # (n_syn, C, 22) or (n_syn, 22)
    feats_ref_raw = catch22_features(reference_data)   # (n_ref, C, 22) or (n_ref, 22)

    # Flatten C dimension if present
    if feats_syn_raw.ndim == 3:
        n_s, C_s, _ = feats_syn_raw.shape
        feats_syn = feats_syn_raw.reshape(n_s, -1)  # (n_syn, C*22)
        feats_ref = feats_ref_raw.reshape(n_ref, -1)
    else:
        feats_syn = feats_syn_raw
        feats_ref = feats_ref_raw

    # Replace NaN/Inf with 0 for robustness
    feats_syn = np.nan_to_num(feats_syn, nan=0.0, posinf=0.0, neginf=0.0)
    feats_ref = np.nan_to_num(feats_ref, nan=0.0, posinf=0.0, neginf=0.0)

    # -----------------------------------------------------------------------
    # 2. Discriminator AUC (logistic regression, 5-fold CV)
    # -----------------------------------------------------------------------
    X_all = np.vstack([feats_syn, feats_ref])
    y_all = np.concatenate([np.zeros(n_syn), np.ones(n_ref)])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    clf = LogisticRegression(max_iter=1000, random_state=0)
    auc_scores = cross_val_score(clf, X_scaled, y_all, cv=5, scoring="roc_auc")
    discriminator_auc = float(auc_scores.mean())

    # -----------------------------------------------------------------------
    # 3. PCA projection (2D) for visualisation
    # -----------------------------------------------------------------------
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    pca_syn = X_pca[:n_syn]
    pca_ref = X_pca[n_syn:]

    # -----------------------------------------------------------------------
    # 4. Convex-hull coverage ratio (what fraction of ref points are inside syn hull)
    # -----------------------------------------------------------------------
    hull_coverage = _hull_coverage(pca_syn, pca_ref)

    # -----------------------------------------------------------------------
    # 5. KDE overlap on individual catch22 axes
    # -----------------------------------------------------------------------
    kde_overlaps = _kde_overlap_batch(feats_syn, feats_ref, n_bins=50)
    mean_kde_overlap = float(np.mean(kde_overlaps))

    # -----------------------------------------------------------------------
    # 6. Save figures
    # -----------------------------------------------------------------------
    out_dir = Path(out_path).parent
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: PCA scatter
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.scatter(pca_ref[:, 0], pca_ref[:, 1], alpha=0.3, s=10, label="Real", color="blue")
    ax1.scatter(pca_syn[:, 0], pca_syn[:, 1], alpha=0.3, s=10, label="Synthetic", color="orange")
    ax1.set_title("PCA of catch22 Features (2D)")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.legend()
    fig1_path = fig_dir / "pca_scatter.png"
    fig1.savefig(fig1_path, dpi=80, bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: KDE overlaps per feature
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.bar(range(len(kde_overlaps)), kde_overlaps, alpha=0.7)
    ax2.set_title("KDE Overlap per Feature")
    ax2.set_xlabel("Feature index")
    ax2.set_ylabel("Overlap [0, 1]")
    ax2.axhline(mean_kde_overlap, color="red", linestyle="--", label=f"Mean={mean_kde_overlap:.3f}")
    ax2.legend()
    fig2_path = fig_dir / "kde_overlaps.png"
    fig2.savefig(fig2_path, dpi=80, bbox_inches="tight")
    plt.close(fig2)

    # Figure 3: Discriminator AUC distribution
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    ax3.bar(range(5), auc_scores, color="steelblue", alpha=0.7)
    ax3.axhline(0.5, color="gray", linestyle="--", label="Random (AUC=0.5)")
    ax3.axhline(discriminator_auc, color="red", linestyle="--", label=f"Mean={discriminator_auc:.3f}")
    ax3.set_title("Discriminator AUC (5-fold CV)")
    ax3.set_xlabel("Fold")
    ax3.set_ylabel("AUC")
    ax3.legend()
    fig3_path = fig_dir / "discriminator_auc.png"
    fig3.savefig(fig3_path, dpi=80, bbox_inches="tight")
    plt.close(fig3)

    # -----------------------------------------------------------------------
    # 7. Write markdown report
    # -----------------------------------------------------------------------
    report_lines = [
        "# TSDiag Coverage Report",
        "",
        "## Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Synthetic series | {n_syn} |",
        f"| Reference series | {n_ref} |",
        f"| Discriminator AUC | {discriminator_auc:.4f} |",
        f"| Mean KDE Overlap | {mean_kde_overlap:.4f} |",
        f"| Convex Hull Coverage | {hull_coverage:.4f} |",
        "",
        "## Interpretation",
        "",
        "- **Discriminator AUC ≈ 0.5**: synthetic and real are indistinguishable.",
        "- **KDE Overlap ≈ 1.0**: distributions match on individual features.",
        "- **Convex Hull Coverage ≈ 1.0**: synthetic data covers the real feature space.",
        "",
        "## Figures",
        "",
        f"![PCA Scatter](figures/pca_scatter.png)",
        f"![KDE Overlaps](figures/kde_overlaps.png)",
        f"![Discriminator AUC](figures/discriminator_auc.png)",
        "",
    ]

    with open(out_path, "w") as f:
        f.write("\n".join(report_lines))

    metrics = {
        "discriminator_auc": discriminator_auc,
        "kde_overlap": mean_kde_overlap,
        "hull_coverage": hull_coverage,
        "n_syn": n_syn,
        "n_ref": n_ref,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
    }
    return metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hull_coverage(syn_pts: np.ndarray, ref_pts: np.ndarray) -> float:
    """Fraction of ref_pts whose 2D projections lie inside the syn convex hull."""
    try:
        from scipy.spatial import ConvexHull, Delaunay
        if len(syn_pts) < 4:
            return 0.0
        hull = ConvexHull(syn_pts)
        tri = Delaunay(syn_pts[hull.vertices])
        inside = tri.find_simplex(ref_pts) >= 0
        return float(inside.mean())
    except Exception:
        return 0.0


def _kde_overlap_batch(feats_a: np.ndarray, feats_b: np.ndarray, n_bins: int = 50) -> np.ndarray:
    """Compute histogram-based overlap coefficient for each feature dimension."""
    n_feats = feats_a.shape[1]
    overlaps = np.zeros(n_feats)
    for j in range(n_feats):
        a = feats_a[:, j]
        b = feats_b[:, j]
        lo = min(a.min(), b.min())
        hi = max(a.max(), b.max())
        if hi == lo:
            overlaps[j] = 1.0
            continue
        bins = np.linspace(lo, hi, n_bins + 1)
        hist_a, _ = np.histogram(a, bins=bins, density=True)
        hist_b, _ = np.histogram(b, bins=bins, density=True)
        bin_width = (hi - lo) / n_bins
        overlaps[j] = float(np.minimum(hist_a, hist_b).sum() * bin_width)
    return overlaps
