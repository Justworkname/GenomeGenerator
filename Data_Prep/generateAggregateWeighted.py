"""
Aggregate evaluation: Our Model vs Refinement vs ProteinMPNN
All compared against backbone CA coords from evaluation_pdb/*.pdb

TO RUN:
    python3 generateAggregateWeighted.py

FOLDER STRUCTURE EXPECTED:
    evaluation_pdb/          - backbone PDB files, e.g. test_0.pdb
    our_model.json           - single JSON with all our model results (interleaved)
    proteinmpnn_outputs/     - folders per protein, each containing a .json file
        test_0/
            *.json           - contains {"detailed_results": [{"sampled_sequence": ...}]}
"""

import json
import glob
import os
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from Evaluation_Code.esmfoldWrapper import esmfold_predictor

# ─────────────────────────────────────────────────────────────────────────────
# Configuration  — edit these paths as needed
# ─────────────────────────────────────────────────────────────────────────────
OUR_MODEL_JSON      = "our_model.json"          # single big JSON file
MPNN_OUTPUTS_FOLDER = "proteinmpnn_outputs"     # folder of per-protein folders
PDB_FOLDER          = "evaluation_pdb"          # backbone PDB files
OUTPUT_DIR          = "outputs/aggregate_rf"
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# PDB parsing — extract CA coords from backbone PDB
# ─────────────────────────────────────────────────────────────────────────────

def parse_pdb_ca(pdb_path):
    """
    Parse CA coordinates from a backbone PDB file.
    Returns np.ndarray of shape [L, 3] or None on failure.
    """
    coords = []
    try:
        with open(pdb_path) as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords.append([x, y, z])
    except (IOError, ValueError) as e:
        print(f"  WARNING: Could not parse {pdb_path}: {e}")
        return None

    if not coords:
        return None
    return np.array(coords, dtype=np.float32)


def load_pdb_lookup(pdb_folder):
    """
    Load all backbone PDBs into a dict: protein_base_name -> np.ndarray [L, 3].
    Filename test_0.pdb -> key "test_0".
    """
    lookup = {}
    for fp in sorted(glob.glob(os.path.join(pdb_folder, "*.pdb"))):
        name = Path(fp).stem          # e.g. "test_0"
        ca = parse_pdb_ca(fp)
        if ca is not None:
            lookup[name] = ca
    print(f"Loaded {len(lookup)} backbone PDB(s) from {pdb_folder}/")
    return lookup


# ─────────────────────────────────────────────────────────────────────────────
# Structural metrics
# ─────────────────────────────────────────────────────────────────────────────

def kabsch_rmsd_tm(pred_ca, true_ca):
    """Kabsch-aligned RMSD and TM-score. Inputs: [L,3] torch tensors."""
    pred_c = pred_ca - pred_ca.mean(dim=0, keepdim=True)
    true_c = true_ca - true_ca.mean(dim=0, keepdim=True)

    H = (pred_c.T @ true_c).float()
    U, S, Vt = torch.linalg.svd(H)
    d = torch.linalg.det(Vt.T @ U.T).item()
    sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d]))
    R = Vt.T @ sign_matrix @ U.T
    pred_aligned = pred_c @ R.T

    dists = torch.norm(pred_aligned - true_c, dim=-1)
    rmsd  = torch.sqrt((dists ** 2).mean()).item()

    L   = pred_ca.shape[0]
    d0  = max(0.5, 1.24 * (L - 15) ** (1/3) - 1.8) if L > 15 else 0.5
    tm  = (1 / (1 + (dists / d0) ** 2)).mean().item()
    return rmsd, tm


def gdt_ts(pred_ca, true_ca, thresholds=(1.0, 2.0, 4.0, 8.0)):
    """GDT-TS after Kabsch alignment. Returns 0-100 score."""
    pred_c = pred_ca - pred_ca.mean(dim=0, keepdim=True)
    true_c = true_ca - true_ca.mean(dim=0, keepdim=True)

    H = (pred_c.T @ true_c).float()
    U, S, Vt = torch.linalg.svd(H)
    d = torch.linalg.det(Vt.T @ U.T).item()
    sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d]))
    R = Vt.T @ sign_matrix @ U.T
    pred_aligned = pred_c @ R.T

    dists = torch.norm(pred_aligned - true_c, dim=-1)
    return 100.0 * np.mean([(dists < t).float().mean().item() for t in thresholds])


def fold_and_score(sequence, ref_ca_np, esmfold):
    """
    Fold sequence using the existing esmfold_predictor wrapper,
    align to ref_ca_np backbone, return metric dict or None.
    ref_ca_np: np.ndarray [L, 3]

    esmfold_predictor.predict_structure(seq) returns:
        coords_full: tensor [L, 37, 3]  (coords_full[:, 1, :] = CA atoms)
        plddt:       tensor [L]
    """
    if not sequence or len(sequence) < 10:
        return None

    coords_full, plddt = esmfold.predict_structure(sequence)
    if coords_full is None or plddt is None:
        return None

    ref_len    = ref_ca_np.shape[0]
    folded_len = coords_full.shape[0]
    L          = min(ref_len, folded_len)
    if L < 5:
        return None

    pred_ca = coords_full[:L, 1, :].cpu()
    ref_ca  = torch.tensor(ref_ca_np[:L], dtype=torch.float32)

    rmsd, tm = kabsch_rmsd_tm(pred_ca, ref_ca)
    gdt      = gdt_ts(pred_ca, ref_ca)
    mean_plddt = plddt[:min(L, plddt.shape[0])].mean().item()

    return {
        "rmsd":     rmsd,
        "tm_score": tm,
        "gdt_ts":   gdt,
        "plddt":    mean_plddt,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_our_model(json_path):
    """
    Parse our model's JSON. Returns dict:
        protein_base_name -> {
            'sampled_sequence': str,
            'refined_sequence': str,
        }
    Only proteins that have BOTH a non-refined AND a refined entry are included.
    protein_name "test_16_A" -> base name "test_16"  (strip trailing _A).
    """
    with open(json_path) as f:
        data = json.load(f)

    entries = data.get("detailed_results", [])

    refined_entries = {}
    for entry in entries:
        if not entry.get("is_refined"):
            continue
        raw_name = entry.get("protein_name", "")
        base     = raw_name[:-2] if raw_name.endswith("_A") else raw_name
        sampled  = entry.get("sampled_sequence", "").replace("X", "")
        refined  = entry.get("refined_sequence", "").replace("X", "")
        if sampled and refined:
            refined_entries[base] = {
                "sampled_sequence": sampled,
                "refined_sequence": refined,
            }

    print(f"Loaded {len(refined_entries)} protein(s) from our model JSON ({json_path})")
    return refined_entries


def load_mpnn_lookup(mpnn_folder):
    """
    Walk proteinmpnn_outputs/test_X/ folders and grab sampled_sequence.
    Returns dict: base_name -> sampled_sequence str.
    """
    lookup = {}
    for folder in sorted(glob.glob(os.path.join(mpnn_folder, "*"))):
        if not os.path.isdir(folder):
            continue
        base = os.path.basename(folder)       # e.g. "test_16"
        json_files = glob.glob(os.path.join(folder, "*.json"))
        for jp in json_files:
            try:
                with open(jp) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                continue

            # Support both formats
            results = data.get("detailed_results", [data])
            for entry in results:
                seq = entry.get("sampled_sequence", "").replace("X", "")
                if seq:
                    lookup[base] = seq
                    break
            if base in lookup:
                break

    print(f"Loaded ProteinMPNN sequences for {len(lookup)} protein(s) from {mpnn_folder}/")
    return lookup


# ─────────────────────────────────────────────────────────────────────────────
# Stats helpers
# ─────────────────────────────────────────────────────────────────────────────

def agg(values):
    if not values:
        return dict(mean=None, median=None, std=None, min=None, max=None, count=0)
    a = np.array(values, dtype=float)
    return dict(mean=float(np.mean(a)), median=float(np.median(a)),
                std=float(np.std(a)), min=float(np.min(a)),
                max=float(np.max(a)), count=len(a))


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    "our_model":   "#6BAED6",
    "refined":     "#74C476",
    "mpnn":        "#FD8D3C",
}
LABELS = {
    "our_model": "Our Model",
    "refined":   "Our Refined",
    "mpnn":      "ProteinMPNN",
}
PLOT_METRICS = [
    ("rmsd",     "RMSD (Å)",   False),
    ("tm_score", "TM-score",   True),
    ("gdt_ts",   "GDT-TS",     True),
    ("plddt",    "pLDDT",      True),
]


def plot_grouped_bar(collectors, plot_dir):
    """Mean ± std grouped bar chart for each metric."""
    types = list(LABELS.keys())
    fig, axes = plt.subplots(1, len(PLOT_METRICS), figsize=(5 * len(PLOT_METRICS), 5))

    for ax, (key, label, higher) in zip(axes, PLOT_METRICS):
        means  = [np.mean(collectors[t][key]) if collectors[t][key] else 0 for t in types]
        stds   = [np.std(collectors[t][key])  if collectors[t][key] else 0 for t in types]
        colors = [COLORS[t] for t in types]
        x      = np.arange(len(types))

        bars = ax.bar(x, means, yerr=stds, color=colors, edgecolor="black",
                      linewidth=0.8, capsize=5, alpha=0.85)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) * 0.05,
                    f"{m:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[t] for t in types], fontsize=10)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_ylabel(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.text(0.97, 0.97, "↑ better" if higher else "↓ better",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color="gray", style="italic")

    plt.suptitle("Mean Metric Comparison vs Backbone", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(plot_dir / "grouped_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: grouped_bar.png")


def plot_box(collectors, plot_dir):
    """Box plots for all three methods."""
    types = list(LABELS.keys())
    fig, axes = plt.subplots(1, len(PLOT_METRICS), figsize=(5 * len(PLOT_METRICS), 5))

    for ax, (key, label, higher) in zip(axes, PLOT_METRICS):
        data   = [collectors[t][key] for t in types if collectors[t][key]]
        lbls   = [LABELS[t] for t in types if collectors[t][key]]
        colors = [COLORS[t] for t in types if collectors[t][key]]

        if not data:
            ax.set_visible(False)
            continue

        bp = ax.boxplot(data, tick_labels=lbls, patch_artist=True, widths=0.5)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)

        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_ylabel(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.text(0.97, 0.97, "↑ better" if higher else "↓ better",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color="gray", style="italic")

    plt.suptitle("Metric Distributions vs Backbone", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(plot_dir / "box_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: box_plots.png")


def plot_all_together(per_protein, plot_dir):
    """Per-protein side-by-side bars for RMSD and TM-score."""
    names  = [r["protein_name"] for r in per_protein]
    n      = len(names)
    types  = list(LABELS.keys())
    width  = 0.25

    for key, label, higher in PLOT_METRICS[:2]:   # RMSD + TM-score
        fig, ax = plt.subplots(figsize=(max(12, n * 0.6), 5))
        x = np.arange(n)

        for j, t in enumerate(types):
            vals = [r.get(f"{t}_{key}", 0) or 0 for r in per_protein]
            ax.bar(x + (j - 1) * width, vals, width, label=LABELS[t],
                   color=COLORS[t], edgecolor="black", linewidth=0.5, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([n[:12] for n in names], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(f"Per-Protein {label}", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fname = f"per_protein_{key}.png"
        plt.savefig(plot_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fname}")


def plot_scatter_improvement(per_protein, plot_dir):
    """
    Scatter: Our Model vs Refined, for RMSD and TM-score.
    Points in the 'improved' half are highlighted.
    """
    for key, label, higher in PLOT_METRICS[:2]:
        pred_vals, ref_vals, names = [], [], []
        for r in per_protein:
            p = r.get(f"our_model_{key}")
            q = r.get(f"refined_{key}")
            if p is not None and q is not None:
                pred_vals.append(p)
                ref_vals.append(q)
                names.append(r["protein_name"])

        if not pred_vals:
            continue

        pred_arr = np.array(pred_vals)
        ref_arr  = np.array(ref_vals)
        improved = (ref_arr < pred_arr) if not higher else (ref_arr > pred_arr)

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(pred_arr[~improved], ref_arr[~improved],
                   c="#AAAAAA", edgecolor="black", s=60, alpha=0.7, label="No improvement")
        ax.scatter(pred_arr[improved], ref_arr[improved],
                   c=COLORS["refined"], edgecolor="black", s=60, alpha=0.9,
                   label=f"Improved ({improved.sum()}/{len(improved)})")

        lims = [min(pred_arr.min(), ref_arr.min()), max(pred_arr.max(), ref_arr.max())]
        margin = (lims[1] - lims[0]) * 0.05
        lims = [lims[0] - margin, lims[1] + margin]
        ax.plot(lims, lims, "k--", alpha=0.4, label="No change")

        ax.set_xlabel(f"Our Model — {label}", fontsize=11)
        ax.set_ylabel(f"Refined — {label}", fontsize=11)
        ax.set_title(f"Refinement Improvement: {label}", fontsize=12, fontweight="bold")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fname = f"scatter_{key}.png"
        plt.savefig(plot_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fname}")


def plot_mpnn_vs_ours(per_protein, plot_dir):
    """Scatter: ProteinMPNN vs Our Model and vs Refined."""
    comparisons = [
        ("our_model", "Our Model"),
        ("refined",   "Our Refined"),
    ]
    for key, label, higher in PLOT_METRICS[:2]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, (ctype, clabel) in zip(axes, comparisons):
            mpnn_vals, other_vals = [], []
            for r in per_protein:
                m = r.get(f"mpnn_{key}")
                o = r.get(f"{ctype}_{key}")
                if m is not None and o is not None:
                    mpnn_vals.append(m)
                    other_vals.append(o)

            if not mpnn_vals:
                ax.set_visible(False)
                continue

            mpnn_arr  = np.array(mpnn_vals)
            other_arr = np.array(other_vals)
            # Points where our method wins
            wins = (other_arr < mpnn_arr) if not higher else (other_arr > mpnn_arr)

            ax.scatter(mpnn_arr[~wins], other_arr[~wins],
                       c="#AAAAAA", edgecolor="black", s=55, alpha=0.7, label="MPNN better")
            ax.scatter(mpnn_arr[wins], other_arr[wins],
                       c=COLORS[ctype], edgecolor="black", s=55, alpha=0.9,
                       label=f"{clabel} better ({wins.sum()}/{len(wins)})")

            lims = [min(mpnn_arr.min(), other_arr.min()), max(mpnn_arr.max(), other_arr.max())]
            mg = (lims[1] - lims[0]) * 0.05
            lims = [lims[0] - mg, lims[1] + mg]
            ax.plot(lims, lims, "k--", alpha=0.4)
            ax.set_xlabel(f"ProteinMPNN — {label}", fontsize=11)
            ax.set_ylabel(f"{clabel} — {label}", fontsize=11)
            ax.set_title(f"MPNN vs {clabel}: {label}", fontsize=11, fontweight="bold")
            ax.set_xlim(lims); ax.set_ylim(lims)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)

        plt.suptitle(f"ProteinMPNN Comparison — {label}", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fname = f"mpnn_vs_ours_{key}.png"
        plt.savefig(plot_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fname}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    # ── Load sources ────────────────────────────────────────────────────────
    print("\n=== Loading data ===")
    pdb_lookup  = load_pdb_lookup(PDB_FOLDER)
    our_lookup  = load_our_model(OUR_MODEL_JSON)
    mpnn_lookup = load_mpnn_lookup(MPNN_OUTPUTS_FOLDER)

    # Only evaluate proteins present in our model (the ~110 tested)
    candidates = sorted(our_lookup.keys())
    print(f"\nEvaluating {len(candidates)} proteins (limited to our model's tested set)")

    # ── Load ESMFold ─────────────────────────────────────────────────────────
    print("\n=== Loading ESMFold ===")
    esmfold = esmfold_predictor(device=DEVICE)

    # ── Per-protein evaluation ───────────────────────────────────────────────
    collectors = {
        "our_model": defaultdict(list),
        "refined":   defaultdict(list),
        "mpnn":      defaultdict(list),
    }
    per_protein = []
    skipped     = []

    for i, base_name in enumerate(candidates):
        ref_ca = pdb_lookup.get(base_name)
        if ref_ca is None:
            print(f"\n[{i+1}/{len(candidates)}] {base_name}: no backbone PDB found, skipping")
            skipped.append(base_name)
            continue

        our_data = our_lookup[base_name]
        mpnn_seq = mpnn_lookup.get(base_name)

        print(f"\n[{i+1}/{len(candidates)}] {base_name}  (backbone L={ref_ca.shape[0]})")

        row = {"protein_name": base_name, "sequence_length": ref_ca.shape[0]}

        # Our model predicted
        seq = our_data["sampled_sequence"]
        print(f"  [our_model]  folding (len={len(seq)})...")
        m = fold_and_score(seq, ref_ca, esmfold)
        if m:
            for k, v in m.items():
                row[f"our_model_{k}"] = v
                collectors["our_model"][k].append(v)
            print(f"    RMSD={m['rmsd']:.3f}  TM={m['tm_score']:.4f}  pLDDT={m['plddt']:.4f}")
        else:
            print(f"    FAILED")

        # Our model refined
        seq = our_data["refined_sequence"]
        print(f"  [refined]    folding (len={len(seq)})...")
        m = fold_and_score(seq, ref_ca, esmfold)
        if m:
            for k, v in m.items():
                row[f"refined_{k}"] = v
                collectors["refined"][k].append(v)
            print(f"    RMSD={m['rmsd']:.3f}  TM={m['tm_score']:.4f}  pLDDT={m['plddt']:.4f}")
        else:
            print(f"    FAILED")

        # ProteinMPNN
        if mpnn_seq:
            print(f"  [mpnn]       folding (len={len(mpnn_seq)})...")
            m = fold_and_score(mpnn_seq, ref_ca, esmfold)
            if m:
                for k, v in m.items():
                    row[f"mpnn_{k}"] = v
                    collectors["mpnn"][k].append(v)
                print(f"    RMSD={m['rmsd']:.3f}  TM={m['tm_score']:.4f}  pLDDT={m['plddt']:.4f}")
            else:
                print(f"    FAILED")
        else:
            print(f"  [mpnn]       no sequence found")

        per_protein.append(row)

    if not per_protein:
        print("\nNo proteins evaluated successfully.")
        return

    # ── Aggregate stats ──────────────────────────────────────────────────────
    print("\n\n" + "=" * 80)
    print(f"AGGREGATE RESULTS  ({len(per_protein)} proteins evaluated, {len(skipped)} skipped)")
    print("=" * 80)

    metric_keys = ["rmsd", "tm_score", "gdt_ts", "plddt"]
    header = f"{'Metric':<12} {'Stat':<8} {'Our Model':>12} {'Refined':>12} {'ProteinMPNN':>13}"
    print(header)
    print("-" * len(header))

    for key in metric_keys:
        stats = {t: agg(collectors[t][key]) for t in ["our_model", "refined", "mpnn"]}
        for stat in ["mean", "median", "std", "min", "max"]:
            label = key if stat == "mean" else ""
            line  = f"{label:<12} {stat:<8}"
            for t in ["our_model", "refined", "mpnn"]:
                v = stats[t].get(stat)
                line += f" {v:>12.4f}" if v is not None else f" {'N/A':>12}"
            print(line)
        print()

    # ── Save plots ───────────────────────────────────────────────────────────
    print("\n=== Generating plots ===")
    plot_grouped_bar(collectors, plot_dir)
    plot_box(collectors, plot_dir)
    plot_all_together(per_protein, plot_dir)
    plot_scatter_improvement(per_protein, plot_dir)
    plot_mpnn_vs_ours(per_protein, plot_dir)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    result = {
        "num_proteins_evaluated": len(per_protein),
        "num_skipped": len(skipped),
        "skipped": skipped,
        "aggregate": {
            t: {k: agg(collectors[t][k]) for k in metric_keys}
            for t in ["our_model", "refined", "mpnn"]
        },
        "per_protein": per_protein,
    }
    json_path = output_dir / "aggregate_results.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nJSON saved to {json_path}")
    print(f"Plots saved to {plot_dir}/")
    print("\nDone.")


if __name__ == "__main__":
    main()