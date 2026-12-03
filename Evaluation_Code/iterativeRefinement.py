import torch

from Evaluation_Code.computeAccuracies import compute_per_residue_relative_errors

# This is the orignial iterative refinement, pretty sure that iterative refinement weighted should always better

def refine_predictions_iteratively(log_probs, true_coords_ca, seq_len, esmfold, 
                                   true_tokens, max_iterations_per_position=20, 
                                   distance_threshold=1.0, device="cpu", verbose=False,
                                   print_iterations=True, num_passes=1):

    log_probs = log_probs.to(device)
    true_coords_ca = true_coords_ca.to(device)
    true_tokens = true_tokens.to(device)
    ones_mask = torch.ones(1, seq_len).cpu()
    true_ca_slice = true_coords_ca[:seq_len].cpu().unsqueeze(0)
    
    top_k = max_iterations_per_position
    _, top_indices = torch.topk(log_probs, k=top_k, dim=-1)
    
    if verbose:
        print(f"\n=== Starting Sequential Refinement ===")
        print(f"Sequence length: {seq_len}, Threshold: {distance_threshold}Å, Passes: {num_passes}")
    
    current_tokens = top_indices[:, 0].clone().cpu()
    current_tokens[0] = true_tokens[0].cpu()
    initial_seq = esmfold.indices_to_sequence(current_tokens[:seq_len])
    
    if verbose:
        print(f"Initial sequence: {initial_seq[:50]}{'...' if len(initial_seq) > 50 else ''}")

    initial_coords_full, initial_plddt = esmfold.predict_structure(initial_seq)
    
    if initial_coords_full is None or initial_plddt is None:
        if verbose:
            print("ERROR: Initial ESMFold prediction failed")
        return initial_seq, None, None, float('inf'), []
    
    initial_coords_ca = initial_coords_full[:, 1, :].cpu()
    initial_errors, initial_mean, _ = compute_per_residue_relative_errors(
        initial_coords_ca.unsqueeze(0), true_ca_slice, ones_mask
    )
    
    current_errors = initial_errors[0, :seq_len].clone()
    best_seq = initial_seq
    best_coords = initial_coords_ca
    best_plddt = initial_plddt
    best_mean_error = initial_mean[0].item()
    total_esmfold_calls = 1
    refinement_history = []
    
    if verbose:
        num_bad = (current_errors[1:] > distance_threshold).sum().item()
        print(f"Initial: mean error {best_mean_error:.3f}Å, {num_bad}/{seq_len-1} positions above threshold")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Multi-pass refinement
    # ═══════════════════════════════════════════════════════════════════════════
    for pass_num in range(1, num_passes + 1):
        print(f"\n=== PASS {pass_num} ===")
        pass_start_error = best_mean_error
        
        for pos in range(1, seq_len):
            if current_errors[pos] <= distance_threshold:
                continue
            
            print(f"\nPosition {pos:3d}: ERROR ({current_errors[pos]:.3f}Å) - testing alternatives...")
            
            original_token = current_tokens[pos].item()
            original_error = current_errors[pos].item()
            best_pos_token = original_token
            best_pos_error = original_error
            best_pos_coords = None
            best_pos_plddt = None
            best_pos_seq = None
            best_pos_all_errors = current_errors.clone()
            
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
                
                test_errors, _, _ = compute_per_residue_relative_errors(
                    test_coords_ca.unsqueeze(0), true_ca_slice, ones_mask
                )
                test_pos_error = test_errors[0, pos].item()
                
                if print_iterations:
                    print(f" - Error: {test_pos_error:.3f}Å (Δ{test_pos_error - original_error:+.3f}Å)", flush=True)
                
                if test_pos_error < best_pos_error:
                    best_pos_token = alt_token
                    best_pos_error = test_pos_error
                    best_pos_coords = test_coords_ca
                    best_pos_plddt = test_plddt
                    best_pos_seq = test_seq
                    best_pos_all_errors = test_errors[0, :seq_len].clone()
                    if print_iterations:
                        print(f"      ✓ NEW BEST for position {pos}!", flush=True)
            
            if best_pos_token != original_token:
                current_tokens[pos] = best_pos_token
                current_errors = best_pos_all_errors
                best_pos_mean = best_pos_all_errors[1:].mean().item()
                
                if best_pos_mean < best_mean_error:
                    best_mean_error = best_pos_mean
                    best_seq = best_pos_seq
                    best_coords = best_pos_coords
                    best_plddt = best_pos_plddt
                
                refinement_history.append({
                    'pass': pass_num, 'position': pos,
                    'original_error': original_error, 'new_error': best_pos_error,
                })
        
        if verbose:
            improvement = pass_start_error - best_mean_error
            print(f"\nPass {pass_num}: {pass_start_error:.3f}Å → {best_mean_error:.3f}Å (Δ{improvement:.3f}Å)")
    
    if verbose:
        total_improvement = initial_mean[0].item() - best_mean_error
        num_bad_final = (current_errors[1:] > distance_threshold).sum().item()
        print(f"\n=== Refinement Complete ===")
        print(f"Total ESMFold calls: {total_esmfold_calls}")
        print(f"Total improvement: {total_improvement:.3f}Å")
        print(f"Bad positions: {(initial_errors[0, 1:seq_len] > distance_threshold).sum().item()} → {num_bad_final}")
    
    return best_seq, best_coords, best_plddt, best_mean_error, refinement_history