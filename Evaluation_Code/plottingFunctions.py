import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


def _plot_error_bars(ax, positions, errors, correct_mask, title, reference_mean=None):
    L = len(positions)
    colors = ['green' if c else 'red' for c in correct_mask]
    ax.bar(positions, errors, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.axhline(y=1.0, color='blue', linestyle='--', linewidth=2, label='1Å threshold')
    ax.axhline(y=2.0, color='orange', linestyle='--', linewidth=1.5, label='2Å threshold')
    ax.axhline(y=5.0, color='purple', linestyle='--', linewidth=1, label='5Å threshold')

    ax.set_xlabel('Residue Position', fontsize=12, fontweight='bold')
    ax.set_ylabel('Distance Error (Å)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlim(-0.5, L - 0.5)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper right')

    mean_err = np.mean(errors)
    within_1A = np.sum(errors <= 1.0) / L * 100
    within_2A = np.sum(errors <= 2.0) / L * 100
    seq_acc = np.sum(correct_mask) / L * 100

    if reference_mean is not None:
        improvement = reference_mean - mean_err
        stats = f'Mean Error: {mean_err:.2f}Å (↓{improvement:.2f}Å) | Seq Acc: {seq_acc:.1f}% | Within 1Å: {within_1A:.1f}% | Within 2Å: {within_2A:.1f}%'
        box_color = 'lightgreen'
    else:
        stats = f'Mean Error: {mean_err:.2f}Å | Seq Acc: {seq_acc:.1f}% | Within 1Å: {within_1A:.1f}% | Within 2Å: {within_2A:.1f}%'
        box_color = 'wheat'

    ax.text(0.02, 0.98, stats, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))


def _truncate_to_length(L, true_seq, pred_seq, distance_errors,
                         refined_seq=None, refined_errors=None):
    true_seq = true_seq[:L]
    pred_seq = pred_seq[:L]
    distance_errors = np.array(distance_errors)[:L].copy()

    if refined_seq is not None:
        refined_seq = refined_seq[:L]
    if refined_errors is not None:
        refined_errors = np.array(refined_errors)[:L].copy()

    return true_seq, pred_seq, distance_errors, refined_seq, refined_errors


def plot_per_residue_accuracy(sample_idx, true_seq, pred_seq, distance_errors,
                               refined_seq=None, refined_errors=None,
                               save_dir="evaluation_plots", protein_name=None):
    Path(save_dir).mkdir(exist_ok=True)

    L = len(true_seq)

    true_seq, pred_seq, distance_errors, refined_seq, refined_errors = \
        _truncate_to_length(L, true_seq, pred_seq, distance_errors,
                            refined_seq, refined_errors)

    positions = np.arange(L)
    correct = np.array([t == p for t, p in zip(true_seq, pred_seq)])

    if L > 0:
        distance_errors[0] = 0.0
        correct[0] = False

    has_refined = refined_seq is not None and refined_errors is not None
    num_panels = 3 if has_refined else 2
    fig, axes = plt.subplots(num_panels, 1, figsize=(max(12, L * 0.3), 4 * num_panels - 2))

    title = f'{protein_name}: Per-Residue Coordinate Accuracy' if protein_name else f'Sample {sample_idx}: Per-Residue Coordinate Accuracy'
    _plot_error_bars(axes[0], positions, distance_errors, correct, title)

    ax2 = axes[1]
    ax2.set_xlim(-0.5, L - 0.5)
    ax2.set_ylim(0, 3)
    ax2.set_xlabel('Residue Position', fontsize=12, fontweight='bold')
    ax2.set_yticks([0.5, 1.5, 2.5])
    ax2.set_yticklabels(['Match', 'Pred', 'True'], fontsize=10)
    ax2.set_title('Sequence Alignment', fontsize=12, fontweight='bold')

    for i, (true_aa, pred_aa) in enumerate(zip(true_seq, pred_seq)):
        ax2.add_patch(mpatches.Rectangle((i - 0.4, 2), 0.8, 0.8,
                      facecolor='lightblue', edgecolor='black', linewidth=0.5))
        ax2.text(i, 2.4, true_aa, ha='center', va='center', fontsize=8, fontweight='bold')

        pred_color = 'lightgreen' if true_aa == pred_aa else 'lightcoral'
        ax2.add_patch(mpatches.Rectangle((i - 0.4, 1), 0.8, 0.8,
                      facecolor=pred_color, edgecolor='black', linewidth=0.5))
        ax2.text(i, 1.4, pred_aa, ha='center', va='center', fontsize=8, fontweight='bold')

        if i == 0:
            ax2.plot(i, 0.5, 'ko', markersize=6)
        elif true_aa == pred_aa:
            ax2.plot(i, 0.5, 'go', markersize=8)
        else:
            ax2.plot(i, 0.5, 'rx', markersize=8, markeredgewidth=2)

    ax2.grid(axis='x', alpha=0.2)

    if has_refined:
        refined_correct = np.array([t == r for t, r in zip(true_seq, refined_seq)])

        if L > 0:
            refined_errors[0] = 0.0
            refined_correct[0] = False

        _plot_error_bars(
            axes[2],
            positions,
            refined_errors,
            refined_correct,
            'After Iterative Refinement',
            reference_mean=np.mean(distance_errors)
        )

    plt.tight_layout()

    if protein_name:
        safe_name = protein_name.replace('/', '_').replace('\\', '_')
        output_path = Path(save_dir) / f"{safe_name}_accuracy.png"
    else:
        output_path = Path(save_dir) / f"sample_{sample_idx}_accuracy.png"

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


def plot_summary_histogram(all_distance_errors, save_dir="evaluation_plots"):
    Path(save_dir).mkdir(exist_ok=True)

    errors = np.array(all_distance_errors)
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(errors, bins=np.linspace(0, 10, 50), alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='1Å threshold')
    ax.axvline(x=2.0, color='orange', linestyle='--', linewidth=2, label='2Å threshold')

    ax.set_xlabel('Distance Error (Å)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Residues', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Per-Residue Distance Errors', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    stats = f'Mean={np.mean(errors):.2f}Å, Median={np.median(errors):.2f}Å, Within 1Å={np.sum(errors <= 1.0) / len(errors) * 100:.1f}%'
    ax.text(0.98, 0.98, stats, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    output_path = Path(save_dir) / "distance_error_distribution.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path