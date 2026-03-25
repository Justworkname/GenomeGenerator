'''
Slightly different than iterative refinement, this has the abillity to have multiple passes
'''

import torch
from Evaluation_Code.computeAccuracies import (
    compute_per_residue_relative_errors,
    compute_tm_score,
    compute_gdt_ts,
)


def _compute_global_score(pred_coords_ca, true_ca_slice, ones_mask, plddt, seq_len,
                          w_tm=0, w_gdt=0, w_rmsd=0, w_dist=1.0):
    from Evaluation_Code.computeAccuracies import compute_rmsd_after_alignment

    tm = compute_tm_score(
        pred_coords_ca[:seq_len].unsqueeze(0),
        true_ca_slice[:, :seq_len],
        ones_mask
    )[0].item()

    gdt = compute_gdt_ts(
        pred_coords_ca[:seq_len].unsqueeze(0),
        true_ca_slice[:, :seq_len],
        ones_mask
    )[0].item()

    rmsd = compute_rmsd_after_alignment(
        pred_coords_ca[:seq_len].unsqueeze(0),
        true_ca_slice[:, :seq_len],
        ones_mask
    )[0].item()

    errors, mean_err, _ = compute_per_residue_relative_errors(
        pred_coords_ca[:seq_len].unsqueeze(0),
        true_ca_slice[:, :seq_len],
        ones_mask
    )
    mean_dist = mean_err[0].item()

    plddt_mean = plddt[:min(seq_len, plddt.shape[0])].mean().item()

    # Invert RMSD: 0 Å -> 1.0, 20+ Å -> 0.0
    rmsd_score = max(0.0, 1.0 - rmsd / 20.0)

    # Invert distance error: 0 error -> 1.0, 10+ Å error -> 0.0
    dist_score = max(0.0, 1.0 - mean_dist / 10.0)

    score = w_tm * tm + w_gdt * (gdt / 100.0) + w_rmsd * rmsd_score + w_dist * dist_score

    return score, {
        'tm_score': tm, 'gdt_ts': gdt, 'rmsd': rmsd,
        'plddt': plddt_mean, 'mean_dist_error': mean_dist
    }, errors



def refine_predictions_iteratively(log_probs, true_coords_ca, seq_len, esmfold, 
                                   true_tokens, max_iterations_per_position=20, 
                                   distance_threshold=1.0, device="cpu", verbose=False,
                                   print_iterations=True, num_passes=1,
                                   w_tm=0.3, w_gdt=0.2, w_rmsd=0.2, w_dist=0.3):
    
    log_probs = log_probs.to(device)
    true_coords_ca = true_coords_ca.to(device)
    true_tokens = true_tokens.to(device)
    ones_mask = torch.ones(1, seq_len).cpu()
    true_ca_slice = true_coords_ca[:seq_len].cpu().unsqueeze(0)
    
    # Top-20 predictions per position
    top_k = 20
    _, top_indices = torch.topk(log_probs, k=top_k, dim=-1)
    
    if verbose:
        print(f"\n=== Starting Sequential Refinement ===")
        print(f"Sequence length: {seq_len}, Threshold: {distance_threshold}Å, Passes: {num_passes}")
        print(f"Decision weights: TM={w_tm}, GDT={w_gdt}, RMSD={w_rmsd}, Dist={w_dist}")
    
    # Initial prediction with position 0 fixed to true
    current_tokens = top_indices[:, 0].clone().cpu()
    current_tokens[0] = true_tokens[0].cpu()
    initial_seq = esmfold.indices_to_sequence(current_tokens[:seq_len])
    
    if verbose:
        print(f"Initial sequence: {initial_seq[:50]}{'...' if len(initial_seq) > 50 else ''}")
    
    # Predict initial structure
    initial_coords_full, initial_plddt = esmfold.predict_structure(initial_seq)
    
    if initial_coords_full is None or initial_plddt is None:
        if verbose:
            print("ERROR: Initial ESMFold prediction failed")
        return initial_seq, None, None, float('inf'), []
    
    initial_coords_ca = initial_coords_full[:, 1, :].cpu()
    
    # Per-residue errors (computed inside _compute_global_score)
    # current_errors set above from initial_err_tensor
    
    # Global score (used to decide WHETHER a substitution is an improvement)
    current_global_score, current_metrics, initial_err_tensor = _compute_global_score(
        initial_coords_ca, true_ca_slice, ones_mask, initial_plddt, seq_len,
        w_tm=w_tm, w_gdt=w_gdt, w_rmsd=w_rmsd, w_dist=w_dist
    )
    current_errors = initial_err_tensor[0, :seq_len].clone()
    
    best_seq = initial_seq
    best_coords = initial_coords_ca
    best_plddt = initial_plddt
    best_mean_error = current_metrics['mean_dist_error']
    best_global_score = current_global_score
    total_esmfold_calls = 1
    refinement_history = []
    
    if verbose:
        num_bad = (current_errors[1:] > distance_threshold).sum().item()
        print(f"Initial: mean error {best_mean_error:.3f}Å, {num_bad}/{seq_len-1} above threshold")
        print(f"  Global score: {current_global_score:.4f} "
              f"(TM={current_metrics['tm_score']:.4f}, "
              f"GDT={current_metrics['gdt_ts']:.2f}, "
              f"RMSD={current_metrics['rmsd']:.2f}Å, "
              f"DistErr={current_metrics['mean_dist_error']:.3f}Å)")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Multi-pass refinement
    # ═══════════════════════════════════════════════════════════════════════════
    for pass_num in range(1, num_passes + 1):
        print(f"\n=== PASS {pass_num} ===")
        pass_start_score = best_global_score
        
        # Randomize position order so each attempt explores differently
        import random
        positions = list(range(1, seq_len))
        random.shuffle(positions)
        
        for pos in positions:
            # Still use per-residue error to decide which positions to try
            if current_errors[pos] <= distance_threshold:
                continue
            
            print(f"\nPosition {pos:3d}: ERROR ({current_errors[pos]:.3f}Å) - testing alternatives...")
            
            original_token = current_tokens[pos].item()
            best_pos_token = original_token
            best_pos_score = current_global_score
            best_pos_coords = None
            best_pos_plddt = None
            best_pos_seq = None
            best_pos_all_errors = current_errors.clone()
            best_pos_metrics = current_metrics.copy()
            
            calls_this_pos = 0
            
            for alt_idx in range(1, top_k):
                if calls_this_pos >= max_iterations_per_position:
                    break
                
                alt_token = top_indices[pos, alt_idx].item()
                alt_aa = esmfold.indices_to_sequence(torch.tensor([alt_token], device='cpu'))
                
                test_tokens = current_tokens.clone()
                test_tokens[pos] = alt_token
                test_seq = esmfold.indices_to_sequence(test_tokens[:seq_len])
                
                test_coords_full, test_plddt = esmfold.predict_structure(test_seq)
                total_esmfold_calls += 1
                calls_this_pos += 1
                
                if print_iterations:
                    print(f"    [Call {calls_this_pos}/{max_iterations_per_position}] Alt {alt_idx} ({alt_aa})", end="", flush=True)
                
                if test_coords_full is None or test_plddt is None:
                    if print_iterations:
                        print(" - FAILED", flush=True)
                    continue
                
                test_coords_ca = test_coords_full[:, 1, :].cpu()
                if len(test_coords_ca) != seq_len:
                    if print_iterations:
                        print(f" - LENGTH MISMATCH", flush=True)
                    continue
                
                # Compute global quality score for this candidate
                test_score, test_metrics, test_err_tensor = _compute_global_score(
                    test_coords_ca, true_ca_slice, ones_mask, test_plddt, seq_len,
                    w_tm=w_tm, w_gdt=w_gdt, w_rmsd=w_rmsd, w_dist=w_dist
                )
                test_errors = test_err_tensor
                
                if print_iterations:
                    delta = test_score - current_global_score
                    print(f" - Score: {test_score:.4f} (Δ{delta:+.4f}) "
                          f"[TM={test_metrics['tm_score']:.3f} "
                          f"GDT={test_metrics['gdt_ts']:.1f} "
                          f"RMSD={test_metrics['rmsd']:.2f} "
                          f"Dist={test_metrics['mean_dist_error']:.2f}Å]", flush=True)
                
                # Keep if global score improves (higher is better)
                if test_score > best_pos_score:
                    best_pos_token = alt_token
                    best_pos_score = test_score
                    best_pos_coords = test_coords_ca
                    best_pos_plddt = test_plddt
                    best_pos_seq = test_seq
                    best_pos_all_errors = test_errors[0, :seq_len].clone()
                    best_pos_metrics = test_metrics.copy()
                    if print_iterations:
                        print(f"      ✓ NEW BEST for position {pos}!", flush=True)
            
            # Commit best alternative
            if best_pos_token != original_token:
                current_tokens[pos] = best_pos_token
                current_errors = best_pos_all_errors
                current_global_score = best_pos_score
                current_metrics = best_pos_metrics
                best_pos_mean = best_pos_all_errors[1:].mean().item()
                
                if best_pos_score > best_global_score:
                    best_global_score = best_pos_score
                    best_mean_error = best_pos_mean
                    best_seq = best_pos_seq
                    best_coords = best_pos_coords
                    best_plddt = best_pos_plddt
                
                refinement_history.append({
                    'pass': pass_num, 'position': pos,
                    'original_score': current_global_score,
                    'new_score': best_pos_score,
                    'tm_score': best_pos_metrics['tm_score'],
                    'gdt_ts': best_pos_metrics['gdt_ts'],
                    'rmsd': best_pos_metrics['rmsd'],
                    'mean_dist_error': best_pos_metrics['mean_dist_error'],
                })
        
        if verbose:
            improvement = best_global_score - pass_start_score
            print(f"\nPass {pass_num}: score {pass_start_score:.4f} → {best_global_score:.4f} (Δ{improvement:+.4f})")
    
    if verbose:
        num_bad_final = (current_errors[1:] > distance_threshold).sum().item()
        print(f"\n=== Refinement Complete ===")
        print(f"Total ESMFold calls: {total_esmfold_calls}")
        print(f"Final global score: {best_global_score:.4f}")
        print(f"Final mean error: {best_mean_error:.3f}Å")
        initial_bad = (initial_err_tensor[0, 1:seq_len] > distance_threshold).sum().item()
        print(f"Bad positions: {initial_bad} → {num_bad_final}")
    
    return best_seq, best_coords, best_plddt, best_mean_error, refinement_history