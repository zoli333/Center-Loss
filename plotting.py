"""Plotting helpers: class-coloured 2D feature plots with the class centers
(white dots, labelled c0..c9, like Fig. 3 of the Center Loss paper), and
multi-panel comparison figures with shared axes."""
import os

import matplotlib
matplotlib.use("Agg")  # no display needed, we only save figures
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def class_color(j):
    return plt.get_cmap("tab10")(j % 10)


def shared_limit(arrays, margin=1.08):
    """Symmetric axis limit (around the origin) that fits every given array."""
    m = max(float(np.abs(a).max()) for a in arrays if a is not None and a.size)
    return m * margin if m > 0 else 1.0


def auto_limit(features, centers=None, percentile=99.9, margin=1.1):
    """Axis limit that fits (nearly) all points: a high percentile of |features|,
    so a few stray points do not shrink the clusters, and all the centers."""
    m = float(np.percentile(np.abs(features), percentile))
    if centers is not None and centers.size:
        m = max(m, float(np.abs(centers).max()))
    return m * margin if m > 0 else 1.0


def _legend_handles(num_classes):
    return [Line2D([0], [0], marker="o", color="w", markerfacecolor=class_color(j),
                   markersize=7, label=str(j)) for j in range(num_classes)]


def draw_features(ax, features, labels, centers=None, lim=None, title=None,
                  point_size=2.0):
    """features: [N, 2], labels: [N], centers: [C, 2] (numpy arrays)."""
    num_classes = int(labels.max()) + 1
    if centers is not None:
        num_classes = max(num_classes, centers.shape[0])
    for j in range(num_classes):
        mask = labels == j
        if mask.any():
            ax.scatter(features[mask, 0], features[mask, 1], s=point_size,
                       color=class_color(j), marker=".", linewidths=0)
    if centers is not None:
        ax.scatter(centers[:, 0], centers[:, 1], s=36, c="white",
                   edgecolors="black", linewidths=1.2, zorder=3)
        for j, (cx, cy) in enumerate(centers):
            ax.annotate("c%d" % j, (cx, cy), xytext=(5, 5), textcoords="offset points",
                        fontsize=9, fontweight="bold", zorder=4)
    if lim is None:
        lim = auto_limit(features, centers)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.98, 0.02, "axes: \u00b1%.3g" % lim, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="0.35")
    if title:
        ax.set_title(title)
    return num_classes


def save_plot(path, features, labels, centers=None, lim=None, title=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    n = draw_features(ax, features, labels, centers, lim, title)
    ax.legend(handles=_legend_handles(n), title="class", loc="center left",
              bbox_to_anchor=(1.01, 0.5), frameon=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def comparison_figure(entries, out_path, shared_axes=False, cols=2, draw_centers=True):
    """entries: list of dicts with keys title, features, labels, centers.

    By default every panel is scaled to its own data (``shared_axes=False``),
    so every panel is readable, like the panels of Fig. 3 in the paper; the axis
    range of each panel is printed in its corner. With ``shared_axes`` every panel
    uses the same limits, so the real sizes can be compared directly (panels with
    small features then look small).
    """
    n = len(entries)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.4 * rows), squeeze=False)
    lim = None
    if shared_axes:
        lim = max(auto_limit(e["features"], e["centers"]) for e in entries)
    num_classes = 0
    for ax, e in zip(axes.ravel(), entries):
        num_classes = max(num_classes, draw_features(
            ax, e["features"], e["labels"], e["centers"] if draw_centers else None, lim, e["title"]))
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.legend(handles=_legend_handles(num_classes), title="class", loc="center right")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def save_npz(path, features, labels, centers, lam, epoch, acc):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, features=features.astype(np.float32), labels=labels,
                        centers=centers.astype(np.float32), lam=float(lam),
                        epoch=int(epoch), acc=float(acc))


def load_npz(path):
    d = np.load(path)
    return {"features": d["features"], "labels": d["labels"], "centers": d["centers"],
            "lam": float(d["lam"]), "epoch": int(d["epoch"]), "acc": float(d["acc"])}
