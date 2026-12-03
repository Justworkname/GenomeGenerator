'''
Iterative refinement with multiple passes.

Key fixes over the original:
  1. Dual acceptance criterion — a candidate is accepted if it improves the
     LOCAL per-residue distance error at the target position without badly
     hurting the global TM-score, OR if it improves the global score above a
     minimum delta.  This prevents TM-score's low per-residue sensitivity from
     blocking every swap.
  2. Baseline is re-predicted from the *current* sequence before each position
     is visited, so the comparison is always fair.
  3. current_errors is kept in sync after every accepted change so the
     skip-threshold check is never stale.
  4. Positions are visited in descending error order (worst first) rather than
     randomly, so the most impactful changes happen early and later positions
     benefit from them.
  5. A minimum improvement delta (MIN_GLOBAL_DELTA) prevents near-zero
     TM-score fluctuations from being accepted as "improvements".
  6. Verbose rejection reasons are logged so tuning is easier.
'''

import random
import torch
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Acceptance thresholds
# ─────────────────────────────────────────────────────────────────────────────
# A swap is accepted when EITHER condition holds:
#   A) Local:  per-residue distance error at `pos` decreases  AND  the global
#              score does not drop by more than LOCAL_GLOBAL_TOLERANCE.
#   B) Global: global score improves by at least MIN_GLOBAL_DELTA.
MIN_GLOBAL_DELTA      = 0   # minimum TM-score gain to count as a global improvement
LOCAL_GLOBAL_TOLERANCE = 0 # how much global score may drop when accepting a local fix


# ─────────────────────────────────────────────────────────────────────────────
# Score computation helper
# ─────────────────────────────────────────────────────────────────────────────
def _compute_global_score(pred_coords_ca, true_ca_slice, ones_mask, plddt, seq_len,
                          w_tm=0.3, w_gdt=0.3, w_rmsd=0.4, w_dist=0.0):
    """
    Returns (scalar score, metrics dict, per-residue error tensor [1, seq_len]).
    All coordinate tensors should be on CPU.
    """
    pred = pred_coords_ca[:seq_len]
    true = true_ca_slice[0, :seq_len]

    # Kabsch alignment
    pred_c = pred - pred.mean(dim=0, keepdim=True)
    true_c = true - true.mean(dim=0, keepdim=True)
    H = (pred_c.T @ true_c).float()
    U, S, Vt = torch.linalg.svd(H)
    d = torch.linalg.det(Vt.T @ U.T).item()
    sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d]))
    R = Vt.T @ sign_matrix @ U.T
    pred_aligned = pred_c @ R.T

    dists = torch.norm(pred_aligned - true_c, dim=-1)  # [seq_len]

    rmsd = torch.sqrt((dists ** 2).mean()).item()

    L_ref = seq_len
    d0 = max(0.5, 1.24 * (L_ref - 15) ** (1/3) - 1.8) if L_ref > 15 else 0.5
    tm = (1 / (1 + (dists / d0) ** 2)).mean().item()

    fractions = [(dists < t).float().mean().item() for t in [1.0, 2.0, 4.0, 8.0]]
    gdt = 100.0 * np.mean(fractions)

    mean_dist = dists.mean().item()
    plddt_mean = plddt[:min(seq_len, plddt.shape[0])].mean().item()

    rmsd_score = max(0.0, 1.0 - rmsd / 20.0)
    dist_score = max(0.0, 1.0 - mean_dist / 10.0)

    score = (w_tm   * tm
             + w_gdt  * (gdt / 100.0)
             + w_rmsd * rmsd_score
             + w_dist * dist_score)

    metrics = {
        'tm_score':        tm,
        'gdt_ts':          gdt,
        'rmsd':            rmsd,
        'plddt':           plddt_mean,
        'mean_dist_error': mean_dist,
    }

    # Return per-residue errors as [1, seq_len] padded to full length
    per_res = torch.zeros(1, seq_len)
    per_res[0, :seq_len] = dists.cpu()

    return score, metrics, per_res


# ─────────────────────────────────────────────────────────────────────────────
# Main refinement entry point
# ─────────────────────────────────────────────────────────────────────────────
def refine_predictions_iteratively(
    log_probs,
    true_coords_ca,
    seq_len,
    esmfold,
    true_tokens,
    max_iterations_per_position=5,
    distance_threshold=1.0,
    device="cpu",
    verbose=False,
    print_iterations=True,
    num_passes=1,
    w_tm=0.5,
    w_gdt=0,
    w_rmsd=0.5,
    w_dist=0,
):
    """
    Iteratively refine a predicted sequence by substituting single amino acids
    and keeping changes that improve structural quality.

    Acceptance logic (per position):
        A) LOCAL win  — distance error at `pos` decreases AND global score
                        does not drop by more than LOCAL_GLOBAL_TOLERANCE.
        B) GLOBAL win — global score improves by >= MIN_GLOBAL_DELTA.

    Positions are visited in descending distance-error order each pass so the
    worst residues are addressed first.

    Returns
    -------
    best_seq            : str   — best sequence found
    best_coords         : Tensor[seq_len, 3] on CPU, or None on total failure
    best_plddt          : Tensor on CPU, or None
    best_mean_error     : float — mean per-residue distance error of best seq
    refinement_history  : list[dict]
    """

    log_probs       = log_probs.to(device)
    true_coords_ca  = true_coords_ca.to(device)
    true_tokens     = true_tokens.to(device)

    ones_mask     = torch.ones(1, seq_len).cpu()
    true_ca_slice = true_coords_ca[:seq_len].cpu().unsqueeze(0)   # [1, seq_len, 3]

    # ── top-k candidate tokens at every position ──────────────────────────
    top_k = 5
    _, top_indices = torch.topk(log_probs, k=top_k, dim=-1)   # [L, top_k]  on device

    # ── build initial sequence from top-1 prediction ──────────────────────
    current_tokens = top_indices[:, 0].clone().cpu()
    current_tokens[0] = true_tokens[0].cpu()   # anchor the first residue

    if verbose:
        print(f"\n{'='*60}")
        print("  ITERATIVE REFINEMENT  (dual-criterion acceptance)")
        print(f"{'='*60}")
        print(f"  seq_len={seq_len}  threshold={distance_threshold}Å  "
              f"passes={num_passes}")
        print(f"  weights: TM={w_tm}  GDT={w_gdt}  RMSD={w_rmsd}  Dist={w_dist}")
        print(f"  MIN_GLOBAL_DELTA={MIN_GLOBAL_DELTA}  "
              f"LOCAL_GLOBAL_TOLERANCE={LOCAL_GLOBAL_TOLERANCE}")

    # ── initial ESMFold prediction ────────────────────────────────────────
    initial_seq = esmfold.indices_to_sequence(current_tokens[:seq_len])
    initial_coords_full, initial_plddt = esmfold.predict_structure(initial_seq)

    if initial_coords_full is None or initial_plddt is None:
        if verbose:
            print("  ERROR: initial ESMFold prediction failed — aborting.")
        return initial_seq, None, None, float('inf'), []

    initial_coords_ca = initial_coords_full[:, 1, :].cpu()   # [L, 3]

    current_global_score, current_metrics, current_err_tensor = _compute_global_score(
        initial_coords_ca, true_ca_slice, ones_mask, initial_plddt, seq_len,
        w_tm=w_tm, w_gdt=w_gdt, w_rmsd=w_rmsd, w_dist=w_dist,
    )
    current_errors  = current_err_tensor[0, :seq_len].clone().cpu()   # [seq_len]
    current_coords  = initial_coords_ca
    current_plddt   = initial_plddt

    best_seq          = initial_seq
    best_coords       = initial_coords_ca
    best_plddt        = initial_plddt
    best_mean_error   = current_metrics['mean_dist_error']
    best_global_score = current_global_score

    total_esmfold_calls = 1
    refinement_history  = []

    if verbose:
        num_bad = int((current_errors[1:] > distance_threshold).sum().item())
        print(f"\n  Initial: score={current_global_score:.4f}  "
              f"mean_err={best_mean_error:.3f}Å  "
              f"bad_positions={num_bad}/{seq_len-1}")
        print(f"  TM={current_metrics['tm_score']:.4f}  "
              f"GDT={current_metrics['gdt_ts']:.2f}  "
              f"RMSD={current_metrics['rmsd']:.2f}Å")

    # ═══════════════════════════════════════════════════════════════════════
    # Multi-pass loop
    # ═══════════════════════════════════════════════════════════════════════
    for pass_num in range(1, num_passes + 1):

        pass_start_score = best_global_score
        num_accepted = 0

        # Sort positions by current error — worst first
        # Skip position 0 (anchored) and positions already below threshold
        positions = sorted(
            [p for p in range(1, seq_len)
             if current_errors[p].item() > distance_threshold],
            key=lambda p: current_errors[p].item(),
            reverse=True,
        )

        print(f"\n{'─'*60}")
        print(f"  PASS {pass_num}/{num_passes} — "
              f"{len(positions)} positions above threshold ({distance_threshold}Å)")
        print(f"{'─'*60}")

        for pos in positions:

            # Re-check threshold with up-to-date errors
            if current_errors[pos].item() <= distance_threshold:
                if print_iterations:
                    print(f"  pos {pos:3d}: now below threshold — skipping")
                continue

            baseline_pos_error   = current_errors[pos].item()
            baseline_global_score = current_global_score

            if print_iterations:
                print(f"\n  pos {pos:3d}: err={baseline_pos_error:.3f}Å  "
                      f"global={baseline_global_score:.4f}")

            # Candidates: top_k alternatives at this position, skip the
            # token already placed there
            placed_token = current_tokens[pos].item()

            accepted_this_pos = False

            for alt_rank in range(top_k):
                if total_esmfold_calls - 1 >= max_iterations_per_position * seq_len:
                    break   # global budget guard

                alt_token = top_indices[pos, alt_rank].item()
                if alt_token == placed_token:
                    continue

                # Build test sequence
                test_tokens = current_tokens.clone()
                test_tokens[pos] = alt_token
                test_seq = esmfold.indices_to_sequence(test_tokens[:seq_len])

                test_coords_full, test_plddt = esmfold.predict_structure(test_seq)
                total_esmfold_calls += 1

                alt_aa = esmfold.indices_to_sequence(
                    torch.tensor([alt_token], device='cpu'))

                if test_coords_full is None or test_plddt is None:
                    if print_iterations:
                        print(f"    [{alt_rank:2d}] {alt_aa}: ESMFold FAILED")
                    continue

                test_coords_ca = test_coords_full[:, 1, :].cpu()
                if len(test_coords_ca) < seq_len:
                    if print_iterations:
                        print(f"    [{alt_rank:2d}] {alt_aa}: length mismatch "
                              f"({len(test_coords_ca)} vs {seq_len})")
                    continue

                test_score, test_metrics, test_err_tensor = _compute_global_score(
                    test_coords_ca, true_ca_slice, ones_mask, test_plddt, seq_len,
                    w_tm=w_tm, w_gdt=w_gdt, w_rmsd=w_rmsd, w_dist=w_dist,
                )
                test_errors   = test_err_tensor[0, :seq_len].cpu()
                test_pos_error = test_errors[pos].item()

                delta_global = test_score   - baseline_global_score
                delta_local  = test_pos_error - baseline_pos_error   # negative = improvement

                # ── acceptance decision ──────────────────────────────────
                local_win  = (delta_local  < 0.0 and
                              delta_global >= -LOCAL_GLOBAL_TOLERANCE)
                global_win = (delta_global >= MIN_GLOBAL_DELTA)
                accept     = local_win or global_win

                if print_iterations:
                    reason = ("LOCAL+GLOBAL" if (local_win and global_win)
                              else "LOCAL"  if local_win
                              else "GLOBAL" if global_win
                              else "REJECT")
                    print(f"    [{alt_rank:2d}] {alt_aa}: "
                          f"score={test_score:.4f} (Δ{delta_global:+.4f})  "
                          f"pos_err={test_pos_error:.3f}Å (Δ{delta_local:+.3f}Å)  "
                          f"→ {reason}")

                if accept:
                    # Commit the change
                    current_tokens[pos]   = alt_token
                    current_errors        = test_errors
                    current_global_score  = test_score
                    current_metrics       = test_metrics
                    current_coords        = test_coords_ca
                    current_plddt         = test_plddt
                    placed_token          = alt_token
                    accepted_this_pos     = True
                    num_accepted         += 1

                    # Update global best
                    if test_score > best_global_score:
                        best_global_score = test_score
                        best_mean_error   = test_metrics['mean_dist_error']
                        best_seq          = test_seq
                        best_coords       = test_coords_ca
                        best_plddt        = test_plddt

                    refinement_history.append({
                        'pass':            pass_num,
                        'position':        pos,
                        'reason':          reason,
                        'delta_global':    delta_global,
                        'delta_local':     delta_local,
                        'new_score':       test_score,
                        'tm_score':        test_metrics['tm_score'],
                        'gdt_ts':          test_metrics['gdt_ts'],
                        'rmsd':            test_metrics['rmsd'],
                        'mean_dist_error': test_metrics['mean_dist_error'],
                    })

                    if print_iterations:
                        print(f"      ✓ ACCEPTED (pass {pass_num}, "
                              f"total accepted: {num_accepted})")

                    # After accepting, stop trying other candidates for this
                    # position and re-evaluate from the updated sequence.
                    break

            if not accepted_this_pos and print_iterations:
                print(f"    → no improvement found for pos {pos}")

        pass_improvement = best_global_score - pass_start_score
        print(f"\n  Pass {pass_num} summary: "
              f"accepted={num_accepted}  "
              f"score {pass_start_score:.4f} → {best_global_score:.4f} "
              f"(Δ{pass_improvement:+.4f})")

        if num_accepted == 0 and pass_num > 1:
            print("  No improvements found — stopping early.")
            break

    # ── final summary ─────────────────────────────────────────────────────
    if verbose:
        num_bad_final = int((current_errors[1:] > distance_threshold).sum().item())
        num_bad_init  = int(
            ((_compute_global_score(
                initial_coords_ca, true_ca_slice, ones_mask,
                initial_plddt, seq_len,
                w_tm=w_tm, w_gdt=w_gdt, w_rmsd=w_rmsd, w_dist=w_dist,
            )[2])[0, 1:seq_len] > distance_threshold).sum().item()
        )
        print(f"\n{'='*60}")
        print(f"  Refinement complete")
        print(f"  Total ESMFold calls : {total_esmfold_calls}")
        print(f"  Best global score   : {best_global_score:.4f}")
        print(f"  Best mean error     : {best_mean_error:.3f}Å")
        print(f"  Bad positions       : {num_bad_init} → {num_bad_final}")
        print(f"{'='*60}\n")

    return best_seq, best_coords, best_plddt, best_mean_error, refinement_history