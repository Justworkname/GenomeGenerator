import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
import json
from tqdm import tqdm
from pathlib import Path
import time

from Evaluation_Code.esmfoldWrapper import esmfold_predictor
from Evaluation_Code.iterativeRefinementWeightedRepeat import refine_predictions_iteratively
from Evaluation_Code.plottingFunctions import plot_per_residue_accuracy, plot_summary_histogram
from Model_code.dataLoader2 import UNK_IDX
from Evaluation_Code.computeAccuracies import (
    compute_rmsd_after_alignment,
    compute_tm_score,
    compute_gdt_ts,
    compute_per_residue_relative_errors,
    compute_per_residue_accuracy,
)

def _save_incremental(json_dir, detailed_results, metrics, eval_start_time):
    total_time = time.time() - eval_start_time
    
    summary = {
        'num_proteins': len(detailed_results),
        'total_time_seconds': total_time,
        'sequence_recovery_mean': float(np.mean(metrics['sequence_accuracy'])) if metrics['sequence_accuracy'] else 0.0,
        'perplexity_mean': float(np.mean(metrics['perplexity'])) if metrics['perplexity'] else 0.0,
        'status': 'in_progress',
    }
    
    if metrics['rmsd']:
        summary.update({
            'rmsd_mean': float(np.mean(metrics['rmsd'])),
            'tm_score_mean': float(np.mean(metrics['tm_score'])),
            'gdt_ts_mean': float(np.mean(metrics['gdt_ts'])),
            'plddt_mean': float(np.mean(metrics['plddt'])),
        })
    
    protein_names = [r['protein_name'] for r in detailed_results if r.get('protein_name')]
    if protein_names:
        unique_names = list(dict.fromkeys(protein_names))
        safe_names = [n.replace('/', '_').replace('\\', '_').replace(' ', '_') for n in unique_names]
        if len(safe_names) == 1:
            filename = f"{safe_names[0]}_evaluation.json"
        elif len(safe_names) <= 5:
            filename = f"{'_'.join(safe_names)}_evaluation.json"
        else:
            filename = f"{safe_names[0]}_and_{len(safe_names)-1}_others_evaluation.json"
    else:
        filename = "evaluation_results.json"
    
    output_file = str(json_dir / filename)
    with open(output_file, 'w') as f:
        json.dump({'summary': summary, 'detailed_results': detailed_results}, f, indent=2, default=str)
    print(f"  [Saved progress: {len(detailed_results)} protein(s) → {output_file}]")

@torch.no_grad()
def evaluate_model(model, dataloader, num_samples=100, device="cpu", 
                   use_refinement=False, max_refinement_iterations=20,
                   refinement_threshold=1.0, num_passes=1, num_attempts=5,
                   save_results=True, create_plots=True, output_dir="outputs"):

    eval_start_time = time.time()
    
    json_dir = Path(output_dir) / "json"
    plot_dir = Path(output_dir) / "plots"
    json_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(device)
    model.to(device)
    model.eval()
    
    esmfold = esmfold_predictor(device=device)

    metrics = {
        'sequence_accuracy': [],
        'perplexity': [],
        'rmsd': [],
        'tm_score': [],
        'gdt_ts': [],
        'plddt': [],
        'mean_distance_error': [],
        'per_residue_distance_errors': [],
        'per_aa_accuracy': defaultdict(list),
        'refined_rmsd': [],
        'refined_tm_score': [],
        'refined_mean_distance_error': [],
        'refined_plddt': [],
        'refinement_improvement': [],
    }
    
    detailed_results = []
    
    print(f"Evaluating model on {num_samples} samples...")
    print(f"Device: {device}")
    print(f"Using Refinement: {use_refinement}")
    if use_refinement:
        print(f"  Max iterations: {max_refinement_iterations}")
        print(f"  Distance threshold: {refinement_threshold}Å")
        print(f"  Num passes: {num_passes}")
        print(f"  Num attempts per protein: {num_attempts}")
    print(f"Output directory: {output_dir}")
    print()
    
    for sample_idx in tqdm(range(num_samples), desc="Evaluating"):
        try:
            batch_data = next(dataloader)
            
            if isinstance(batch_data, tuple) and len(batch_data) == 2:
                batch, names = batch_data
                protein_id, chain_id = names[0]
                protein_name = f"{protein_id}_{chain_id}"
            else:
                batch = batch_data
                protein_name = None

            if len(batch) == 5:
                x_tokens, coords, mask, residue_idx, chain_encoding = batch
                residue_idx = residue_idx.to(device)
                chain_encoding = chain_encoding.to(device)
            elif len(batch) == 3:
                x_tokens, coords, mask = batch
                B, L = x_tokens.shape
                residue_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
                chain_encoding = torch.zeros(B, L, dtype=torch.long, device=device)
            else:
                continue
            
            x_tokens = x_tokens[:1].to(device)
            coords = coords[:1].to(device)
            mask = mask[:1].to(device)
            residue_idx = residue_idx[:1]
            chain_encoding = chain_encoding[:1]
            
            if mask.sum() == 0 or (x_tokens == UNK_IDX).all():
                continue
            
            if coords.dim() == 3:
                coords = coords.unsqueeze(2)
            
            if torch.isnan(coords).any() or torch.isinf(coords).any():
                coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

            log_probs = model(coords, x_tokens, mask, mask, residue_idx, chain_encoding)

            pred_tokens = torch.argmax(log_probs, dim=-1)[0]
            true_tokens = x_tokens[0]
            seq_len = int(mask[0].sum().item())
            
            pred_seq = esmfold.indices_to_sequence(pred_tokens[:seq_len])
            true_seq = esmfold.indices_to_sequence(true_tokens[:seq_len])

            acc, per_aa_acc = compute_per_residue_accuracy(pred_tokens, true_tokens, mask[0])
            metrics['sequence_accuracy'].append(acc)
            for aa_name, aa_acc in per_aa_acc.items():
                metrics['per_aa_accuracy'][aa_name].append(aa_acc)
            
            nll = F.nll_loss(log_probs[0, :seq_len], true_tokens[:seq_len], reduction='mean')
            metrics['perplexity'].append(torch.exp(nll).item())

            if pred_seq and len(pred_seq) >= 10:
                pred_coords_full, pred_plddt = esmfold.predict_structure(pred_seq)
                true_coords_ca = coords[0, :seq_len, 1, :].cpu()
                
                if pred_coords_full is not None and pred_plddt is not None:
                    pred_coords_ca = pred_coords_full[:, 1, :].cpu()
                    ones_mask = torch.ones(1, seq_len)
                    
                    rmsd = compute_rmsd_after_alignment(pred_coords_ca.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)[0].item()
                    tm = compute_tm_score(pred_coords_ca.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)[0].item()
                    gdt = compute_gdt_ts(pred_coords_ca.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)[0].item()
                    per_res_errors, mean_err, _ = compute_per_residue_relative_errors(pred_coords_ca.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)
                    
                    metrics['rmsd'].append(rmsd)
                    metrics['tm_score'].append(tm)
                    metrics['gdt_ts'].append(gdt)
                    metrics['plddt'].append(pred_plddt.mean().item())
                    metrics['mean_distance_error'].append(mean_err[0].item())
                    metrics['per_residue_distance_errors'].append(per_res_errors[0].cpu())
                    
                    actual_attempts = num_attempts if use_refinement else 1
                    
                    for attempt in range(actual_attempts):

                        base_name = protein_name if protein_name else f"sample_{sample_idx}"
                        attempt_name = f"{base_name}_attempt{attempt+1}" if actual_attempts > 1 else base_name
                        
                        sample_result = {
                            'protein_name': base_name,
                            'attempt': attempt + 1,
                            'num_attempts': actual_attempts,
                            'sequence_length': seq_len,
                            'native_sequence': true_seq,
                            'sampled_sequence': pred_seq,
                        }
                        
                        refined_seq_for_plot = None
                        refined_errors_for_plot = None
                        
                        if use_refinement:
                            if actual_attempts > 1:
                                print(f"\n{'─'*40}")
                                print(f"  Attempt {attempt+1}/{actual_attempts} for {base_name}")
                                print(f"{'─'*40}")
                            
                            refined_seq, refined_coords, refined_plddt, refined_mean_err, _ = \
                                refine_predictions_iteratively(
                                    log_probs[0], true_coords_ca, seq_len, esmfold, x_tokens[0],
                                    max_iterations_per_position=max_refinement_iterations,
                                    distance_threshold=refinement_threshold,
                                    device=device,
                                    verbose=(sample_idx == 0 and attempt == 0),
                                    print_iterations=True,
                                    num_passes=num_passes
                                )
                            
                            if refined_coords is not None:
                                refined_errors_tensor, _, _ = compute_per_residue_relative_errors(
                                    refined_coords.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)
                                refined_rmsd = compute_rmsd_after_alignment(
                                    refined_coords.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)[0].item()
                                refined_tm = compute_tm_score(
                                    refined_coords.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)[0].item()
                                refined_gdt = compute_gdt_ts(
                                    refined_coords.unsqueeze(0), true_coords_ca.unsqueeze(0), ones_mask)[0].item()
                                
                                metrics['refined_rmsd'].append(refined_rmsd)
                                metrics['refined_tm_score'].append(refined_tm)
                                metrics['refined_mean_distance_error'].append(refined_mean_err)
                                metrics['refined_plddt'].append(refined_plddt.mean().item())
                                metrics['refinement_improvement'].append(mean_err[0].item() - refined_mean_err)
                                
                                sample_result['refined_sequence'] = refined_seq
                                sample_result['refined_rmsd'] = refined_rmsd
                                sample_result['refined_tm_score'] = refined_tm
                                sample_result['refined_gdt_ts'] = refined_gdt
                                sample_result['refined_mean_distance_error'] = refined_mean_err
                                sample_result['refined_plddt'] = refined_plddt.mean().item()
                                sample_result['refinement_improvement'] = mean_err[0].item() - refined_mean_err
                                
                                refined_seq_for_plot = refined_seq
                                refined_errors_for_plot = refined_errors_tensor[0, :seq_len].cpu().numpy()
                                
                                if actual_attempts > 1:
                                    print(f"  Attempt {attempt+1} result: RMSD={refined_rmsd:.2f}Å "
                                          f"TM={refined_tm:.4f} MeanErr={refined_mean_err:.3f}Å")
                        
                        if create_plots and sample_idx < 20:
                            plot_suffix = f"_attempt{attempt+1}" if actual_attempts > 1 else ""
                            plot_name = f"{base_name}{plot_suffix}" if base_name else None
                            plot_per_residue_accuracy(
                                sample_idx=sample_idx,
                                true_seq=true_seq,
                                pred_seq=pred_seq,
                                distance_errors=per_res_errors[0, :seq_len].cpu().numpy(),
                                refined_seq=refined_seq_for_plot,
                                refined_errors=refined_errors_for_plot,
                                save_dir=plot_dir,
                                protein_name=plot_name
                            )
                        
                        detailed_results.append(sample_result)
                        
                        if save_results:
                            _save_incremental(json_dir, detailed_results, metrics, eval_start_time)
                    
                    if actual_attempts > 1:
                        attempt_results = detailed_results[-actual_attempts:]
                        best = min(
                            [r for r in attempt_results if 'refined_mean_distance_error' in r],
                            key=lambda r: r['refined_mean_distance_error'],
                            default=None
                        )
                        if best:
                            print(f"\n  ★ Best attempt for {base_name}: attempt {best['attempt']} "
                                  f"(MeanErr={best['refined_mean_distance_error']:.3f}Å, "
                                  f"RMSD={best['refined_rmsd']:.2f}Å, "
                                  f"TM={best['refined_tm_score']:.4f})")
                else:
                    sample_result = {
                        'protein_name': protein_name if protein_name else f"sample_{sample_idx}",
                        'attempt': 1,
                        'num_attempts': 1,
                        'sequence_length': seq_len,
                        'native_sequence': true_seq,
                        'sampled_sequence': pred_seq,
                    }
                    detailed_results.append(sample_result)
            else:
                sample_result = {
                    'protein_name': protein_name if protein_name else f"sample_{sample_idx}",
                    'attempt': 1,
                    'num_attempts': 1,
                    'sequence_length': seq_len,
                    'native_sequence': true_seq,
                    'sampled_sequence': pred_seq,
                }
                detailed_results.append(sample_result)
            
        except Exception as e:
            print(f"\nError on sample {sample_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    total_time_seconds = time.time() - eval_start_time
    
    summary = {
        'num_proteins': len(metrics['sequence_accuracy']),
        'num_attempts_per_protein': num_attempts if use_refinement else 1,
        'total_results': len(detailed_results),
        'total_time_seconds': total_time_seconds,
        'sequence_recovery_mean': float(np.mean(metrics['sequence_accuracy'])) if metrics['sequence_accuracy'] else 0.0,
        'perplexity_mean': float(np.mean(metrics['perplexity'])) if metrics['perplexity'] else 0.0,
    }
    
    if len(metrics['rmsd']) > 0:
        summary.update({
            'rmsd_mean': float(np.mean(metrics['rmsd'])),
            'tm_score_mean': float(np.mean(metrics['tm_score'])),
            'gdt_ts_mean': float(np.mean(metrics['gdt_ts'])),
            'plddt_mean': float(np.mean(metrics['plddt'])),
        })
    
    if len(metrics['refined_rmsd']) > 0:
        summary.update({
            'refined_rmsd_mean': float(np.mean(metrics['refined_rmsd'])),
            'refined_tm_score_mean': float(np.mean(metrics['refined_tm_score'])),
            'refined_mean_distance_error_mean': float(np.mean(metrics['refined_mean_distance_error'])),
            'refined_plddt_mean': float(np.mean(metrics['refined_plddt'])),
            'average_refinement_improvement': float(np.mean(metrics['refinement_improvement'])),
        })
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nProteins evaluated: {summary['num_proteins']}")
    if use_refinement and num_attempts > 1:
        print(f"Attempts per protein: {num_attempts}")
        print(f"Total results (all attempts): {summary['total_results']}")
    print(f"Total time: {total_time_seconds:.1f}s ({total_time_seconds/60:.1f}min)")
    print(f"\nSequence Recovery: {summary['sequence_recovery_mean']:.4f}")
    print(f"Perplexity: {summary['perplexity_mean']:.2f}")
    
    if 'rmsd_mean' in summary:
        print(f"\n3D Structure Metrics:")
        print(f"  RMSD: {summary['rmsd_mean']:.2f} Å")
        print(f"  TM-score: {summary['tm_score_mean']:.3f}")
        print(f"  GDT-TS: {summary['gdt_ts_mean']:.2f}")
        print(f"  pLDDT: {summary['plddt_mean']:.4f}")
        
        if metrics['mean_distance_error']:
            print(f"  Mean distance error: {np.mean(metrics['mean_distance_error']):.2f} Å")
        
        if 'refined_rmsd_mean' in summary:
            print(f"\nRefinement Results (across all attempts):")
            print(f"  Refined RMSD: {summary['refined_rmsd_mean']:.2f} Å")
            print(f"  Refined TM-score: {summary['refined_tm_score_mean']:.3f}")
            print(f"  Refined Mean Distance Error: {summary['refined_mean_distance_error_mean']:.2f} Å")
            print(f"  Average Improvement: {summary['average_refinement_improvement']:.2f} Å")
    
    if metrics['per_aa_accuracy']:
        per_aa_summary = {
            aa: {'mean': float(np.mean(accs)), 'count': len(accs)}
            for aa, accs in metrics['per_aa_accuracy'].items()
        }
        
        print(f"\nTop 5 Most Accurate Amino Acids:")
        for aa, stats in sorted(per_aa_summary.items(), key=lambda x: x[1]['mean'], reverse=True)[:5]:
            print(f"  {aa}: {stats['mean']:.4f} (n={stats['count']})")
        
        print(f"\nBottom 5 Least Accurate Amino Acids:")
        for aa, stats in sorted(per_aa_summary.items(), key=lambda x: x[1]['mean'])[:5]:
            print(f"  {aa}: {stats['mean']:.4f} (n={stats['count']})")
    
    if save_results:
        summary['status'] = 'complete'
        _save_incremental(json_dir, detailed_results, metrics, eval_start_time)
        protein_names = [r['protein_name'] for r in detailed_results if r.get('protein_name')]
        if protein_names:
            unique_names = list(dict.fromkeys(protein_names))
            safe_names = [n.replace('/', '_').replace('\\', '_').replace(' ', '_') for n in unique_names]
            if len(safe_names) == 1:
                filename = f"{safe_names[0]}_evaluation.json"
            elif len(safe_names) <= 5:
                filename = f"{'_'.join(safe_names)}_evaluation.json"
            else:
                filename = f"{safe_names[0]}_and_{len(safe_names)-1}_others_evaluation.json"
        else:
            filename = "evaluation_results.json"
        
        final_output_file = str(json_dir / filename)
        with open(final_output_file, 'w') as f:
            summary['status'] = 'complete'
            json.dump({'summary': summary, 'detailed_results': detailed_results}, f, indent=2, default=str)
        print(f"\nFinal results saved to: {final_output_file}")

    if create_plots and metrics['per_residue_distance_errors']:
        all_errors = []
        for errors in metrics['per_residue_distance_errors']:
            all_errors.extend(errors[errors != float('inf')].numpy())
        histogram_path = plot_summary_histogram(all_errors, save_dir=plot_dir)
        print(f"Summary histogram saved to: {histogram_path}")
    
    print("="*60 + "\n")
    
    return summary, detailed_results