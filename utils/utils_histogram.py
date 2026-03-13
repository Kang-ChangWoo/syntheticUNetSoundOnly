"""
Histogram comparison utilities for FOA energy maps vs depth SH maps.

Provides:
    - SH1 reconstruction (energy from FOA coeffs, depth from SH projection)
    - Normalisation utilities (flatten, clip, [0,1] normalise)
    - Histogram metrics (Pearson, Spearman, JS distance, Wasserstein)
    - Plotting (overlay histogram, side-by-side maps)

Adapted from EDA/_5_compare-dist/compare_pressure_depth_hist.py
"""

import math
import numpy as np
from typing import Dict, Tuple, Optional

from scipy.stats import pearsonr, spearmanr, wasserstein_distance
from scipy.spatial.distance import jensenshannon


# ==========================================
# Array utilities
# ==========================================

def flatten_valid(arr: np.ndarray) -> np.ndarray:
    """Flatten array and remove non-finite values."""
    arr = np.asarray(arr, dtype=np.float32).ravel()
    return arr[np.isfinite(arr)]


def normalize_01(x: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]."""
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def clip_percentile(x: np.ndarray, pct: float = 99.5) -> np.ndarray:
    """Clip to [100-pct, pct] percentile range."""
    lo = np.percentile(x, 100 - pct)
    hi = np.percentile(x, pct)
    if lo > hi:
        lo, hi = hi, lo
    return np.clip(x, lo, hi)


# ==========================================
# Histogram construction & metrics
# ==========================================

def make_common_hist(
    x: np.ndarray,
    y: np.ndarray,
    bins: int = 64,
    value_range: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build histograms over the same bin edges."""
    if value_range is None:
        all_vals = np.concatenate([x, y])
        vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
        if math.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        value_range = (vmin, vmax)
    hx, edges = np.histogram(x, bins=bins, range=value_range, density=False)
    hy, _ = np.histogram(y, bins=edges, density=False)
    return hx.astype(np.float64), hy.astype(np.float64), edges


def hist_metrics(hx: np.ndarray, hy: np.ndarray) -> Dict[str, float]:
    """Compute histogram-level comparison metrics."""
    out = {}

    if np.std(hx) > 1e-12 and np.std(hy) > 1e-12:
        out["hist_pearson"] = float(pearsonr(hx, hy)[0])
        out["hist_spearman"] = float(spearmanr(hx, hy)[0])
    else:
        out["hist_pearson"] = float('nan')
        out["hist_spearman"] = float('nan')

    px = hx / (hx.sum() + 1e-12)
    py = hy / (hy.sum() + 1e-12)

    try:
        out["js_distance"] = float(jensenshannon(px, py))
    except Exception:
        out["js_distance"] = float('nan')

    bin_idx = np.arange(len(hx), dtype=np.float64)
    try:
        out["hist_wasserstein"] = float(wasserstein_distance(bin_idx, bin_idx, px, py))
    except Exception:
        out["hist_wasserstein"] = float('nan')

    return out


def pixel_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Pixel-level Pearson and Spearman correlation."""
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan'), float('nan')
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


# ==========================================
# Full comparison between two maps
# ==========================================

def compare_maps(
    energy_map: np.ndarray,
    depth_sh_map: np.ndarray,
    bins: int = 64,
    clip_pct: float = 99.5,
) -> Dict:
    """
    Compare an energy map (from FOA) with a depth SH map via histograms.

    Both inputs should be 2D arrays of the same shape (H, W).
    Returns a dict with all metrics + histogram arrays for plotting.

    Args:
        energy_map:   (H, W) reconstructed energy from FOA coefficients
        depth_sh_map: (H, W) reconstructed depth from SH1 projection
        bins:         Number of histogram bins
        clip_pct:     Percentile for outlier clipping
    Returns:
        dict with keys:
            metrics:  dict of scalar metrics (Pearson, JS, Wasserstein, etc.)
            hist_energy, hist_depth, edges: histogram arrays for plotting
    """
    e = flatten_valid(energy_map)
    d = flatten_valid(depth_sh_map)

    n = min(len(e), len(d))
    if n == 0:
        return {"metrics": {}, "hist_energy": None, "hist_depth": None, "edges": None}

    e, d = e[:n], d[:n]

    # Clip outliers
    e = clip_percentile(e, clip_pct)
    d = clip_percentile(d, clip_pct)

    # Normalise to [0, 1] for fair comparison
    e_norm = normalize_01(e)
    d_norm = normalize_01(d)

    # Pixel-level correlation
    val_pearson, val_spearman = pixel_corr(e_norm, d_norm)

    # Histogram comparison
    hx, hy, edges = make_common_hist(e_norm, d_norm, bins=bins)
    hm = hist_metrics(hx, hy)

    metrics = {
        "n_pixels": int(n),
        "value_pearson": val_pearson,
        "value_spearman": val_spearman,
        **hm,
    }

    return {
        "metrics": metrics,
        "hist_energy": hx,
        "hist_depth": hy,
        "edges": edges,
    }


# ==========================================
# Plotting
# ==========================================

def plot_histogram_overlay(
    hist_energy, hist_depth, edges, metrics, save_path,
    label_energy="Energy (FOA→SH1)",
    label_depth="Depth (SH1 approx)",
    title="Histogram Comparison",
):
    """
    Plot side-by-side histogram overlay with metrics panel.
    Requires matplotlib (imported locally to avoid top-level dependency).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.4

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Bar overlay
    ax = axes[0]
    ax.bar(centers - width / 2, hist_energy, width=width, alpha=0.7, label=label_energy, color='steelblue')
    ax.bar(centers + width / 2, hist_depth, width=width, alpha=0.7, label=label_depth, color='coral')
    ax.set_xlabel("Normalised Value")
    ax.set_ylabel("Count")
    ax.set_title(f"Histogram Overlay — {title}")
    ax.legend(fontsize=9)

    # Panel 2: Density curves
    ax = axes[1]
    pe = hist_energy / (hist_energy.sum() + 1e-12)
    pd = hist_depth / (hist_depth.sum() + 1e-12)
    ax.plot(centers, pe, '-o', markersize=3, label=label_energy, color='steelblue')
    ax.plot(centers, pd, '-s', markersize=3, label=label_depth, color='coral')
    ax.fill_between(centers, pe, alpha=0.2, color='steelblue')
    ax.fill_between(centers, pd, alpha=0.2, color='coral')
    ax.set_xlabel("Normalised Value")
    ax.set_ylabel("Probability")
    ax.set_title("Density Comparison")
    ax.legend(fontsize=9)

    # Panel 3: Metrics
    ax = axes[2]
    ax.axis('off')
    lines = [
        f"Pixels:        {metrics.get('n_pixels', 'N/A')}",
        "",
        "--- Pixel-level ---",
        f"Pearson r:     {metrics.get('value_pearson', float('nan')):.4f}",
        f"Spearman rho:  {metrics.get('value_spearman', float('nan')):.4f}",
        "",
        "--- Histogram ---",
        f"Hist Pearson:  {metrics.get('hist_pearson', float('nan')):.4f}",
        f"Hist Spearman: {metrics.get('hist_spearman', float('nan')):.4f}",
        f"JS Distance:   {metrics.get('js_distance', float('nan')):.4f}",
        f"Wasserstein:   {metrics.get('hist_wasserstein', float('nan')):.4f}",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=10, fontfamily='monospace', verticalalignment='top',
            bbox=dict(facecolor='lightyellow', alpha=0.8, pad=8))
    ax.set_title("Metrics Summary")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_map_comparison(
    energy_map, depth_sh_map, save_path, title="Map Comparison",
):
    """Plot side-by-side normalised maps (energy vs depth SH)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    e_norm = normalize_01(energy_map.astype(np.float32))
    d_norm = normalize_01(depth_sh_map.astype(np.float32))

    fig, axes = plt.subplots(1, 2, figsize=(16, 4))

    im0 = axes[0].imshow(e_norm, cmap='inferno', aspect='auto', vmin=0, vmax=1)
    axes[0].set_title(f'Energy (FOA → SH1) — {title}')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.025, pad=0.02)

    im1 = axes[1].imshow(d_norm, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    axes[1].set_title(f'Depth (SH1 approx) — {title}')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.025, pad=0.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
