from __future__ import annotations

from pathlib import Path

import os

_matplotlib_cache = (Path.cwd() / "outputs" / "logs" / "matplotlib").resolve()
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from assert_kth.utils.runtime import ensure_dir

# Try to import UMAP; fall back to PCA-only if unavailable
_UMAP_AVAILABLE = False
try:
    import umap
    _UMAP_AVAILABLE = True
except ImportError:
    pass


def finite_hist_bins(values: np.ndarray, target_bins: int) -> np.ndarray:
    """Return histogram bins that remain valid for degenerate metric arrays."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return np.linspace(-0.5, 0.5, 2)
    lo = float(finite.min())
    hi = float(finite.max())
    value_range = hi - lo
    bins = min(target_bins, max(5, int(np.sqrt(finite.size))))
    pad = max(abs(lo) * 1e-6, abs(hi) * 1e-6, value_range * 0.05, 1e-6)
    return np.linspace(lo - pad, hi + pad, bins + 1)


def plot_metric_by_layer(metric_name: str, values: dict[str, dict[str, float]], output_dir: str) -> str:
    """Plot one layer-wise metric from evaluation output."""
    ensure_dir(output_dir)
    layers = sorted(int(key) for key in values.keys())
    ys = [values[str(layer)][metric_name] for layer in layers]
    plt.figure(figsize=(8, 4))
    plt.plot(layers, ys, marker="o")
    plt.xlabel("Layer")
    plt.ylabel(metric_name.replace("_", " ").title())
    plt.title(f"{metric_name.replace('_', ' ').title()} by Layer")
    plt.grid(alpha=0.3)
    out_path = Path(output_dir) / f"{metric_name}_by_layer.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return str(out_path)


def plot_metric_heatmap(results: dict[str, Any], output_dir: str) -> str:
    """Generate a publication-quality heatmap of all metrics across methods."""
    ensure_dir(output_dir)
    data = []
    for method, metrics in results.items():
        row = {"Method": method}
        row.update(metrics["overall"])
        data.append(row)
    
    df = pd.DataFrame(data)
    # Pivot for heatmap: Method vs Metric
    df_melted = df.melt(id_vars=["Method"], var_name="Metric", value_name="Score")
    
    fig = px.density_heatmap(
        df_melted, x="Metric", y="Method", z="Score",
        color_continuous_scale="Viridis",
        title="Comparative Performance Heatmap",
        text_auto=".3f"
    )
    fig.update_layout(template="plotly_dark")
    
    out_path = Path(output_dir) / "metric_heatmap.html"
    fig.write_html(str(out_path))
    return str(out_path)


def plot_activation_projection_interactive(
    original: np.ndarray,
    reconstructed: np.ndarray,
    layers: np.ndarray,
    tokens: list[str],
    output_dir: str,
    max_points: int = 500,
) -> str:
    """Project activations with interactive tooltips showing tokens and layers."""
    ensure_dir(output_dir)
    limit = min(len(original), max_points)
    
    pca = PCA(n_components=2)
    joined = np.concatenate([original[:limit], reconstructed[:limit]], axis=0)
    points = pca.fit_transform(joined)
    
    df = pd.DataFrame({
        "PC1": points[:, 0],
        "PC2": points[:, 1],
        "Type": ["Original"] * limit + ["Reconstructed"] * limit,
        "Token": tokens[:limit] * 2,
        "Layer": layers[:limit].tolist() * 2
    })
    
    fig = px.scatter(
        df, x="PC1", y="PC2", color="Type", symbol="Type",
        hover_data=["Token", "Layer"],
        title="Interactive Activation Space Projection (PCA)",
        opacity=0.7
    )
    fig.update_layout(template="plotly_dark")
    
    out_path = Path(output_dir) / "activation_projection_interactive.html"
    fig.write_html(str(out_path))
    return str(out_path)


def plot_error_histogram(errors: np.ndarray, output_dir: str) -> str:
    """Plot the per-sample reconstruction-error distribution."""
    ensure_dir(output_dir)
    plt.figure(figsize=(8, 4))
    plt.hist(errors, bins=finite_hist_bins(errors, 30), color="#3f7cac", edgecolor="black", alpha=0.85)
    plt.xlabel("Per-sample reconstruction MSE")
    plt.ylabel("Count")
    plt.title("Reconstruction Error Histogram")
    out_path = Path(output_dir) / "reconstruction_error_histogram.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return str(out_path)


def plot_activation_projection(
    original: np.ndarray,
    reconstructed: np.ndarray,
    output_dir: str,
    max_points: int = 500,
) -> str:
    """Project original and reconstructed activations into a shared PCA plane."""
    ensure_dir(output_dir)
    limit = min(len(original), max_points)
    pca = PCA(n_components=2)
    joined = np.concatenate([original[:limit], reconstructed[:limit]], axis=0)
    points = pca.fit_transform(joined)
    original_points = points[:limit]
    reconstructed_points = points[limit:]
    plt.figure(figsize=(6, 6))
    plt.scatter(original_points[:, 0], original_points[:, 1], s=18, alpha=0.6, label="Original")
    plt.scatter(reconstructed_points[:, 0], reconstructed_points[:, 1], s=18, alpha=0.6, label="Reconstructed")
    plt.title("PCA Projection of Activation Spaces")
    plt.legend()
    out_path = Path(output_dir) / "activation_projection_pca.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return str(out_path)


def plot_activation_projection_umap(
    original: np.ndarray,
    reconstructed: np.ndarray,
    output_dir: str,
    max_points: int = 500,
) -> str:
    """Project original and reconstructed activations using UMAP (fallback to PCA if unavailable)."""
    ensure_dir(output_dir)
    limit = min(len(original), max_points)
    joined = np.concatenate([original[:limit], reconstructed[:limit]], axis=0)

    if _UMAP_AVAILABLE:
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        points = reducer.fit_transform(joined)
        suffix = "_umap"
        method_name = "UMAP"
    else:
        pca = PCA(n_components=2)
        points = pca.fit_transform(joined)
        suffix = "_pca_fallback"
        method_name = "PCA (UMAP unavailable)"

    original_points = points[:limit]
    reconstructed_points = points[limit:]
    plt.figure(figsize=(6, 6))
    plt.scatter(original_points[:, 0], original_points[:, 1], s=18, alpha=0.6, label="Original")
    plt.scatter(reconstructed_points[:, 0], reconstructed_points[:, 1], s=18, alpha=0.6, label="Reconstructed")
    plt.title(f"{method_name} Projection of Activation Spaces")
    plt.legend()
    out_path = Path(output_dir) / f"activation_projection{suffix}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return str(out_path)


def plot_explanation_diversity(
    explanation_counts: dict[str, int],
    explanation_embeddings: np.ndarray,
    output_dir: str,
) -> str:
    """Plot explanation template diversity and embedding-space spread."""
    ensure_dir(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Template concentration bar chart
    common = sorted(explanation_counts.items(), key=lambda x: -x[1])[:10]
    labels = [x[0][:55] + ("..." if len(x[0]) > 55 else "") for x in reversed(common)]
    values = [x[1] for x in reversed(common)]
    axes[0].barh(labels, values, color="#457b9d")
    axes[0].set_title("Explanation Template Concentration (top 10)")
    axes[0].set_xlabel("count")

    # Embedding-space PCA spread
    limit = min(len(explanation_embeddings), 500)
    pca = PCA(n_components=2)
    points = pca.fit_transform(explanation_embeddings[:limit])
    axes[1].scatter(points[:, 0], points[:, 1], s=12, alpha=0.55, color="#264653")
    axes[1].set_title(f"Explanation Embedding Spread (PCA, {len(set(explanation_counts.values()))} unique)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")

    fig.suptitle("Explanation Diversity Diagnostics", y=1.03)
    fig.tight_layout()
    out_path = Path(output_dir) / "explanation_diversity.png"
    fig.savefig(out_path, dpi=160)
    plt.close()
    return str(out_path)


def write_qualitative_cards(cards: list[dict], output_dir: str) -> str:
    """Write token-level qualitative examples as a Markdown artifact."""
    ensure_dir(output_dir)
    out_path = Path(output_dir) / "qualitative_cards.md"
    lines = ["# Token-Level Qualitative Cards", ""]
    for index, card in enumerate(cards, start=1):
        lines.extend(
            [
                f"## Example {index}",
                f"- Token: `{card['token']}`",
                f"- Layer: `{card['layer']}`",
                f"- Context: {card['context']}",
                f"- Explanation: {card['explanation']}",
                f"- Cosine: {card['cosine']:.4f}",
                f"- MSE: {card['mse']:.4f}",
                f"- Neighbor contexts: {' | '.join(card['neighbors'])}",
                "",
            ]
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)
