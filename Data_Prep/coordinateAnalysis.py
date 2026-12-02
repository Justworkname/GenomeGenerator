"""
Pairwise structural similarity of all backbone PDB files.

Computes TM-score and RMSD between every pair of CA backbones,
then produces:
  - pairwise TM-score heatmap
  - pairwise RMSD heatmap
  - histogram of all pairwise TM-scores
  - hierarchical clustering dendrogram

TO RUN:
    python3 structural_similarity.py
"""

import os
import glob
import numpy as np
import torch
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
PDB_FOLDER = "evaluation_pdb"
OUTPUT_DIR = "outputs/structural_similarity"


# ─────────────────────────────────────────────────────────────────────────────
# PDB parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_pdb_ca(pdb_path):
    coords = []
    try:
        with open(pdb_path) as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                    coords.append([x, y, z])
    except (IOError, ValueError) as e:
        print(f"  WARNING: Could not parse {pdb_path}: {e}")
        return None
    return np.array(coords, dtype=np.float32) if coords else None


def load_all_pdbs(pdb_folder):
    """Load all PDB files, return sorted list of (name, ca_coords)."""
    entries = []
    for fp in sorted(glob.glob(os.path.join(pdb_folder, "*.pdb"))):
        name = Path(fp).stem
        ca = parse_pdb_ca(fp)
        if ca is not None:
            entries.append((name, ca))
        else:
            print(f"  Skipping {name}: no CA atoms found")
    print(f"Loaded {len(entries)} PDB structures from {pdb_folder}/")
    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Structural metrics
# ─────────────────────────────────────────────────────────────────────────────

def kabsch_rmsd_tm(ca_a, ca_b):
    """
    Kabsch-aligned RMSD and TM-score between two CA coord arrays.
    Truncates to the shorter length. Returns (rmsd, tm_score).
    ca_a, ca_b: np.ndarray [L, 3]
    """
    L = min(len(ca_a), len(ca_b))
    a = torch.tensor(ca_a[:L], dtype=torch.float32)
    b = torch.tensor(ca_b[:L], dtype=torch.float32)

    a_c = a - a.mean(dim=0, keepdim=True)
    b_c = b - b.mean(dim=0, keepdim=True)

    H = (a_c.T @ b_c).float()
    U, S, Vt = torch.linalg.svd(H)
    d = torch.linalg.det(Vt.T @ U.T).item()
    sign_mat = torch.diag(torch.tensor([1.0, 1.0, d]))
    R = Vt.T @ sign_mat @ U.T
    a_aligned = a_c @ R.T

    dists = torch.norm(a_aligned - b_c, dim=-1)
    rmsd  = torch.sqrt((dists ** 2).mean()).item()

    d0 = max(0.5, 1.24 * (L - 15) ** (1/3) - 1.8) if L > 15 else 0.5
    tm = (1 / (1 + (dists / d0) ** 2)).mean().item()

    return rmsd, tm


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_pairwise(entries):
    """
    Compute all-vs-all RMSD and TM-score matrices.
    Returns (names, rmsd_matrix, tm_matrix) as np.ndarrays.
    """
    n = len(entries)
    names      = [e[0] for e in entries]
    rmsd_mat   = np.zeros((n, n), dtype=np.float32)
    tm_mat     = np.ones((n, n),  dtype=np.float32)   # diagonal = 1.0

    total = n * (n - 1) // 2
    done  = 0

    for i in range(n):
        for j in range(i + 1, n):
            rmsd, tm = kabsch_rmsd_tm(entries[i][1], entries[j][1])
            rmsd_mat[i, j] = rmsd_mat[j, i] = rmsd
            tm_mat[i, j]   = tm_mat[j, i]   = tm
            done += 1
            if done % 500 == 0 or done == total:
                print(f"  {done}/{total} pairs computed...", end="\r")

    print()
    return names, rmsd_mat, tm_mat


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_heatmap(matrix, names, title, filename, cmap, vmin, vmax, plot_dir):
    n = len(names)
    # For large n, skip individual tick labels to keep it readable
    show_labels = n <= 60

    fig_size = max(10, n * 0.18)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    if show_labels:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticklabels(names, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{n} proteins", fontsize=11)
        ax.set_ylabel(f"{n} proteins", fontsize=11)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def plot_histogram(tm_mat, plot_dir):
    n = tm_mat.shape[0]
    # Upper triangle only (exclude diagonal)
    upper = tm_mat[np.triu_indices(n, k=1)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(upper, bins=50, color="#6BAED6", edgecolor="white", linewidth=0.5, alpha=0.9)

    mean_tm = upper.mean()
    median_tm = np.median(upper)
    ax.axvline(mean_tm,   color="#E34A33", linewidth=1.8, linestyle="--",
               label=f"Mean: {mean_tm:.3f}")
    ax.axvline(median_tm, color="#31A354", linewidth=1.8, linestyle=":",
               label=f"Median: {median_tm:.3f}")

    ax.set_xlabel("TM-score", fontsize=12)
    ax.set_ylabel("Number of pairs", fontsize=12)
    ax.set_title("Distribution of Pairwise TM-scores", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Annotate similarity zones
    ax.axvspan(0.0,  0.3,  alpha=0.06, color="red",    label="Different fold")
    ax.axvspan(0.3,  0.5,  alpha=0.06, color="orange", label="Similar topology")
    ax.axvspan(0.5,  1.0,  alpha=0.06, color="green",  label="Same fold")

    # Stats box
    stats_text = (
        f"N pairs: {len(upper)}\n"
        f"Mean:    {mean_tm:.3f}\n"
        f"Median:  {median_tm:.3f}\n"
        f"Std:     {upper.std():.3f}\n"
        f"Min:     {upper.min():.3f}\n"
        f"Max:     {upper.max():.3f}\n"
        f"TM>0.5:  {(upper > 0.5).mean()*100:.1f}%\n"
        f"TM<0.3:  {(upper < 0.3).mean()*100:.1f}%"
    )
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#CCCCCC"))

    plt.tight_layout()
    plt.savefig(plot_dir / "tm_score_histogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: tm_score_histogram.png")


def plot_dendrogram(tm_mat, names, plot_dir):
    """
    Hierarchical clustering dendrogram using TM-score distance (1 - TM).
    """
    n = len(names)
    dist_mat = 1.0 - tm_mat
    np.fill_diagonal(dist_mat, 0.0)

    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")

    fig_w = max(14, n * 0.22)
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    show_labels = n <= 80
    dendrogram(
        Z,
        labels=names if show_labels else None,
        ax=ax,
        color_threshold=0.5,
        leaf_rotation=90,
        leaf_font_size=6 if show_labels else 0,
    )

    ax.set_xlabel("Protein" if show_labels else f"{n} proteins", fontsize=11)
    ax.set_ylabel("Distance  (1 − TM-score)", fontsize=11)
    ax.set_title("Hierarchical Clustering of Backbone Structures", fontsize=13, fontweight="bold")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.6,
               label="TM=0.5 threshold (same fold)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(plot_dir / "dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: dendrogram.png")


def plot_length_vs_similarity(entries, tm_mat, plot_dir):
    """Scatter: length difference vs TM-score for all pairs."""
    lengths = np.array([len(e[1]) for e in entries])
    n = len(lengths)

    idx_i, idx_j = np.triu_indices(n, k=1)
    len_diffs = np.abs(lengths[idx_i] - lengths[idx_j])
    tm_vals   = tm_mat[idx_i, idx_j]

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(len_diffs, tm_vals, alpha=0.3, s=8,
                    c=tm_vals, cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label="TM-score")

    ax.set_xlabel("Absolute length difference (residues)", fontsize=11)
    ax.set_ylabel("TM-score", fontsize=11)
    ax.set_title("Length Difference vs Structural Similarity", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / "length_vs_similarity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: length_vs_similarity.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    print(f"\n=== Loading PDB backbones from {PDB_FOLDER}/ ===")
    entries = load_all_pdbs(PDB_FOLDER)
    if len(entries) < 2:
        print("Need at least 2 structures to compare.")
        return

    n = len(entries)
    print(f"\n=== Computing {n*(n-1)//2} pairwise comparisons ===")
    names, rmsd_mat, tm_mat = compute_pairwise(entries)

    print(f"\n=== Generating plots ===")

    # TM-score heatmap (higher = more similar, green)
    tm_cmap = LinearSegmentedColormap.from_list(
        "tm", ["#2166AC", "#F7F7F7", "#1A9641"], N=256)
    plot_heatmap(tm_mat, names,
                 title="Pairwise TM-score (1.0 = identical)",
                 filename="tm_score_heatmap.png",
                 cmap=tm_cmap, vmin=0, vmax=1,
                 plot_dir=plot_dir)

    # RMSD heatmap (lower = more similar, inverted)
    rmsd_cmap = LinearSegmentedColormap.from_list(
        "rmsd", ["#1A9641", "#F7F7F7", "#D73027"], N=256)
    plot_heatmap(rmsd_mat, names,
                 title="Pairwise RMSD (Å) — lower = more similar",
                 filename="rmsd_heatmap.png",
                 cmap=rmsd_cmap, vmin=0, vmax=np.percentile(rmsd_mat, 95),
                 plot_dir=plot_dir)

    plot_histogram(tm_mat, plot_dir)
    plot_dendrogram(tm_mat, names, plot_dir)
    plot_length_vs_similarity(entries, tm_mat, plot_dir)

    # ── Summary stats ────────────────────────────────────────────────────────
    upper = tm_mat[np.triu_indices(n, k=1)]
    lengths = [len(e[1]) for e in entries]

    print(f"\n{'='*60}")
    print(f"STRUCTURAL DIVERSITY SUMMARY  ({n} proteins)")
    print(f"{'='*60}")
    print(f"  Sequence lengths:  min={min(lengths)}  max={max(lengths)}  mean={np.mean(lengths):.1f}")
    print(f"  Pairwise TM-score: mean={upper.mean():.3f}  median={np.median(upper):.3f}  std={upper.std():.3f}")
    print(f"  TM > 0.5 (same fold):      {(upper > 0.5).mean()*100:.1f}% of pairs")
    print(f"  TM < 0.3 (different fold): {(upper < 0.3).mean()*100:.1f}% of pairs")
    print(f"  Most similar pair:  TM={upper.max():.3f}")
    print(f"  Most different pair: TM={upper.min():.3f}")

    # Save matrices as numpy for later use
    np.save(output_dir / "tm_matrix.npy",   tm_mat)
    np.save(output_dir / "rmsd_matrix.npy", rmsd_mat)
    np.save(output_dir / "names.npy",       np.array(names))
    print(f"\nMatrices saved to {output_dir}/")
    print(f"Plots saved to {plot_dir}/")
    print("Done.")


if __name__ == "__main__":
    main()