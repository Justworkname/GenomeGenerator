import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
import json
from tqdm import tqdm
from pathlib import Path
import time

from Evaluation_Code.esmfoldWrapperFull import esmfold_predictor
from Evaluation_Code.iterativeRefinementWeightedRepeat import refine_predictions_iteratively
from Evaluation_Code.plottingFunctions import plot_per_residue_accuracy, plot_summary_histogram
from Model_code.dataLoader2 import UNK_IDX, idx_to_aa


def _kabsch_rmsd_tm(pred_ca, true_ca):
    """
    Inline Kabsch-aligned RMSD and TM-score — identical to training eval.
    pred_ca, true_ca: [L, 3] CPU tensors.
    Returns (rmsd, tm_score).
    """
    pred_c = pred_ca - pred_ca.mean(dim=0, keepdim=True)
    true_c = true_ca - true_ca.mean(dim=0, keepdim=True)

    H = (pred_c.T @ true_c).float()
    U, S, Vt = torch.linalg.svd(H)
    d = torch.linalg.det(Vt.T @ U.T).item()
    sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d]))
    R = Vt.T @ sign_matrix @ U.T
    pred_aligned = pred_c @ R.T

    dists = torch.norm(pred_aligned - true_c, dim=-1)
    rmsd = torch.sqrt((dists ** 2).mean()).item()

    L_ref = pred_ca.shape[0]
    d0 = max(0.5, 1.24 * (L_ref - 15) ** (1/3) - 1.8) if L_ref > 15 else 0.5
    tm = (1 / (1 + (dists / d0) ** 2)).mean().item()

    return rmsd, tm


def _save_incremental(json_dir, detailed_results, metrics, eval_start_time):
    total_time = time.time() - eval_start_time

    # Strip internal tensor fields that aren't JSON-serializable
    clean_results = [
        {k: v for k, v in r.items() if not k.startswith('_')}
        for r in detailed_results
    ]

    summary = {
        'num_proteins': len(detailed_results),
        'total_time_seconds': total_time,
        'sequence_recovery_mean': float(np.mean(metrics['sequence_accuracy'])) if metrics['sequence_accuracy'] else 0.0,
        'perplexity_mean': float(np.mean(metrics['perplexity'])) if metrics['perplexity'] else 0.0,
        'status': 'in_progress',
    }
    if metrics['rmsd']:
        summary.update({
            'rmsd_mean':     float(np.mean(metrics['rmsd'])),
            'tm_score_mean': float(np.mean(metrics['tm_score'])),
            'plddt_mean':    float(np.mean(metrics['plddt'])),
            'ub_tm_mean':    float(np.mean(metrics['upper_bound_tm'])) if metrics['upper_bound_tm'] else 0.0,
            'ub_rmsd_mean':  float(np.mean(metrics['upper_bound_rmsd'])) if metrics['upper_bound_rmsd'] else 0.0,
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
        json.dump({'summary': summary, 'detailed_results': clean_results}, f, indent=2, default=str)
    print(f"  [Saved progress: {len(detailed_results)} protein(s) → {output_file}]")


@torch.no_grad()
def evaluate_model(model, dataloader, num_samples=100, device="cpu",
                   use_refinement=False, max_refinement_iterations=20,
                   refinement_threshold=1.0, num_passes=2, num_attempts=5,
                   sampling_temperature=0.2,
                   save_results=True, create_plots=True, output_dir="outputs"):

    eval_start_time = time.time()

    json_dir = Path(output_dir) / "json"
    plot_dir = Path(output_dir) / "plots"
    json_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    device_str = device if isinstance(device, str) else str(device)
    device = torch.device(device_str)
    model.to(device)
    model.eval()
    esmfold = esmfold_predictor(device=device_str)

    metrics = {
        'sequence_accuracy':  [],
        'perplexity':         [],
        'rmsd':               [],
        'tm_score':           [],
        'plddt':              [],
        'upper_bound_tm':     [],
        'upper_bound_rmsd':   [],
        'per_aa_accuracy':    defaultdict(list),
        'refined_rmsd':       [],
        'refined_tm_score':   [],
        'refined_plddt':      [],
        'refinement_improvement': [],
    }

    detailed_results = []

    print(f"Evaluating model on {num_samples} samples...")
    print(f"Device: {device}")
    print(f"Num attempts: {num_attempts}  Sampling temperature: {sampling_temperature}")
    print(f"Use refinement: {use_refinement}")
    if use_refinement:
        print(f"  Max iterations: {max_refinement_iterations}")
        print(f"  Distance threshold: {refinement_threshold}Å")
        print(f"  Num passes: {num_passes}")
    print(f"Output directory: {output_dir}\n")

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
                residue_idx    = residue_idx.to(device)
                chain_encoding = chain_encoding.to(device)
            elif len(batch) == 3:
                x_tokens, coords, mask = batch
                B, L = x_tokens.shape
                residue_idx    = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
                chain_encoding = torch.zeros(B, L, dtype=torch.long, device=device)
            else:
                continue

            x_tokens       = x_tokens[:1].to(device)
            coords         = coords[:1].to(device)
            mask           = mask[:1].to(device)
            residue_idx    = residue_idx[:1]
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
            seq_len     = int(mask[0].sum().item())

            pred_seq = esmfold.indices_to_sequence(pred_tokens[:seq_len])
            true_seq = esmfold.indices_to_sequence(true_tokens[:seq_len])

            # ── Sequence accuracy ─────────────────────────────────────────
            valid_mask = mask[0].bool()
            seq_acc = (pred_tokens[valid_mask] == true_tokens[valid_mask]).float().mean().item()
            metrics['sequence_accuracy'].append(seq_acc)

            for aa_idx in range(21):
                positions = (true_tokens[valid_mask] == aa_idx)
                if positions.sum() > 0:
                    aa_name = idx_to_aa.get(aa_idx, 'UNK')
                    acc = (pred_tokens[valid_mask][positions] == aa_idx).float().mean().item()
                    metrics['per_aa_accuracy'][aa_name].append(acc)

            nll = F.nll_loss(log_probs[0, :seq_len], true_tokens[:seq_len], reduction='mean')
            metrics['perplexity'].append(torch.exp(nll).item())

            if not pred_seq or len(pred_seq) < 10:
                detailed_results.append({
                    'protein_name': protein_name or f"sample_{sample_idx}",
                    'sequence_length': seq_len,
                    'native_sequence': true_seq,
                    'note': 'sequence too short for ESMFold',
                })
                continue

            crystal_ca = coords[0, :seq_len, 1, :].cpu()
            base_name  = protein_name or f"sample_{sample_idx}"

            # ── Upper bound: ESMFold(true_seq) vs crystal ─────────────────
            ub_tm, ub_rmsd = None, None
            true_coords_esm, _ = esmfold.predict_structure(true_seq)
            if true_coords_esm is not None:
                ub_len = min(true_coords_esm.shape[0], seq_len)
                ub_rmsd, ub_tm = _kabsch_rmsd_tm(
                    true_coords_esm[:, 1, :].cpu()[:ub_len],
                    crystal_ca[:ub_len]
                )
                metrics['upper_bound_tm'].append(ub_tm)
                metrics['upper_bound_rmsd'].append(ub_rmsd)
                print(f"\n  [{base_name}] Upper bound: RMSD={ub_rmsd:.2f}Å  TM={ub_tm:.4f}")

            # ── Attempt loop ──────────────────────────────────────────────
            best_attempt_result = None

            for attempt in range(num_attempts):
                if attempt == 0:
                    attempt_pred_tokens = pred_tokens
                else:
                    scaled_logits = log_probs[0, :seq_len] / sampling_temperature
                    probs = torch.softmax(scaled_logits, dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    attempt_pred_tokens = pred_tokens.clone()
                    attempt_pred_tokens[:seq_len] = sampled

                attempt_pred_seq = esmfold.indices_to_sequence(attempt_pred_tokens[:seq_len])

                sample_result = {
                    'protein_name':     base_name,
                    'attempt':          attempt + 1,
                    'num_attempts':     num_attempts,
                    'sequence_length':  seq_len,
                    'native_sequence':  true_seq,
                    'sampled_sequence': attempt_pred_seq,
                    'upper_bound_tm':   ub_tm,
                    'upper_bound_rmsd': ub_rmsd,
                }

                attempt_coords_full, attempt_plddt = esmfold.predict_structure(attempt_pred_seq)

                if attempt_coords_full is not None and attempt_plddt is not None:
                    attempt_ca = attempt_coords_full[:, 1, :].cpu()
                    min_len    = min(attempt_ca.shape[0], seq_len)

                    attempt_rmsd, attempt_tm = _kabsch_rmsd_tm(
                        attempt_ca[:min_len],
                        crystal_ca[:min_len]
                    )
                    plddt_mean = attempt_plddt.mean().item()

                    # Record aggregate metrics from attempt 0 only
                    if attempt == 0:
                        metrics['rmsd'].append(attempt_rmsd)
                        metrics['tm_score'].append(attempt_tm)
                        metrics['plddt'].append(plddt_mean)

                    ub_str = f"  ({attempt_tm / ub_tm * 100:.1f}% of UB)" if ub_tm else ""
                    print(f"  Attempt {attempt+1}/{num_attempts} for {base_name}: "
                          f"RMSD={attempt_rmsd:.2f}Å  TM={attempt_tm:.4f}{ub_str}")

                    sample_result.update({
                        'rmsd':     attempt_rmsd,
                        'tm_score': attempt_tm,
                        'plddt':    plddt_mean,
                            'pred_tokens': attempt_pred_tokens.cpu().tolist(),  # ← JSON-serializable
                    })

                    # Store the actual tensor separately for refinement (not saved to JSON)
                    sample_result['_pred_tokens_tensor'] = attempt_pred_tokens.clone()

                    if best_attempt_result is None or attempt_tm > best_attempt_result.get('tm_score', 0):
                        best_attempt_result = sample_result

                    if create_plots and sample_idx < 20:
                        plot_per_residue_accuracy(
                            sample_idx=sample_idx,
                            true_seq=true_seq,
                            pred_seq=attempt_pred_seq,
                            distance_errors=np.zeros(min_len),
                            refined_seq=None,
                            refined_errors=None,
                            save_dir=plot_dir,
                            protein_name=f"{base_name}_attempt{attempt+1}" if num_attempts > 1 else base_name,
                        )

                detailed_results.append(sample_result)
                if save_results:
                    _save_incremental(json_dir, detailed_results, metrics, eval_start_time)

            # ── Select best attempt then refine ───────────────────────────
            if num_attempts > 1 and best_attempt_result and 'tm_score' in best_attempt_result:
                ub_str = (f"  {best_attempt_result['tm_score']/ub_tm*100:.1f}% of UB"
                          if ub_tm else "")
                print(f"\n  ★ Best for {base_name}: attempt {best_attempt_result['attempt']} "
                      f"(TM={best_attempt_result['tm_score']:.4f}  "
                      f"RMSD={best_attempt_result['rmsd']:.2f}Å){ub_str}")

            if use_refinement and best_attempt_result and 'tm_score' in best_attempt_result:
                print(f"\n  [Refining best attempt {best_attempt_result['attempt']}]")

                # Reconstruct log_probs context for the best attempt's tokens
                best_tokens = best_attempt_result.get('_pred_tokens_tensor', pred_tokens)

                refined_seq, refined_coords, refined_plddt, _, _ = \
                    refine_predictions_iteratively(
                        log_probs[0], crystal_ca, seq_len, esmfold, x_tokens[0],
                        max_iterations_per_position=max_refinement_iterations,
                        distance_threshold=refinement_threshold,
                        device=device,
                        verbose=(sample_idx == 0),
                        print_iterations=True,
                        num_passes=num_passes,
                    )

                if refined_coords is not None:
                    ref_len = min(refined_coords.shape[0], seq_len)
                    refined_rmsd, refined_tm = _kabsch_rmsd_tm(
                        refined_coords[:ref_len].cpu(),
                        crystal_ca[:ref_len]
                    )
                    refined_plddt_mean = refined_plddt.mean().item()

                    metrics['refined_rmsd'].append(refined_rmsd)
                    metrics['refined_tm_score'].append(refined_tm)
                    metrics['refined_plddt'].append(refined_plddt_mean)
                    metrics['refinement_improvement'].append(
                        best_attempt_result['tm_score'] - refined_tm)

                    ub_str = f"  ({refined_tm/ub_tm*100:.1f}% of UB)" if ub_tm else ""
                    print(f"  Refined: RMSD={refined_rmsd:.2f}Å  TM={refined_tm:.4f}{ub_str}")

                    # Add refined result as a new entry linked to the best attempt
                    refined_result = {
                        'protein_name':     base_name,
                        'attempt':          best_attempt_result['attempt'],
                        'is_refined':       True,
                        'sequence_length':  seq_len,
                        'native_sequence':  true_seq,
                        'sampled_sequence': best_attempt_result['sampled_sequence'],
                        'refined_sequence': refined_seq,
                        'rmsd':             best_attempt_result['rmsd'],
                        'tm_score':         best_attempt_result['tm_score'],
                        'refined_rmsd':     refined_rmsd,
                        'refined_tm_score': refined_tm,
                        'refined_plddt':    refined_plddt_mean,
                        'upper_bound_tm':   ub_tm,
                        'upper_bound_rmsd': ub_rmsd,
                    }
                    detailed_results.append(refined_result)

                    if create_plots and sample_idx < 20:
                        plot_per_residue_accuracy(
                            sample_idx=sample_idx,
                            true_seq=true_seq,
                            pred_seq=best_attempt_result['sampled_sequence'],
                            distance_errors=np.zeros(ref_len),
                            refined_seq=refined_seq,
                            refined_errors=None,
                            save_dir=plot_dir,
                            protein_name=f"{base_name}_refined",
                        )

                    if save_results:
                        _save_incremental(json_dir, detailed_results, metrics, eval_start_time)

        except Exception as e:
            print(f"\nError on sample {sample_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time_seconds = time.time() - eval_start_time

    summary = {
        'num_proteins':           len(metrics['sequence_accuracy']),
        'num_attempts':           num_attempts,
        'total_results':          len(detailed_results),
        'total_time_seconds':     total_time_seconds,
        'sequence_recovery_mean': float(np.mean(metrics['sequence_accuracy'])) if metrics['sequence_accuracy'] else 0.0,
        'perplexity_mean':        float(np.mean(metrics['perplexity'])) if metrics['perplexity'] else 0.0,
    }

    if metrics['rmsd']:
        summary.update({
            'rmsd_mean':     float(np.mean(metrics['rmsd'])),
            'tm_score_mean': float(np.mean(metrics['tm_score'])),
            'plddt_mean':    float(np.mean(metrics['plddt'])),
        })

    if metrics['upper_bound_tm']:
        ub_mean = float(np.mean(metrics['upper_bound_tm']))
        summary.update({
            'upper_bound_tm_mean':   ub_mean,
            'upper_bound_rmsd_mean': float(np.mean(metrics['upper_bound_rmsd'])),
            'model_pct_of_ub':       float(np.mean(metrics['tm_score'])) / ub_mean * 100 if metrics['tm_score'] else 0.0,
        })

    if metrics['refined_rmsd']:
        summary.update({
            'refined_rmsd_mean':     float(np.mean(metrics['refined_rmsd'])),
            'refined_tm_score_mean': float(np.mean(metrics['refined_tm_score'])),
            'refined_plddt_mean':    float(np.mean(metrics['refined_plddt'])),
        })

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nProteins evaluated:  {summary['num_proteins']}")
    print(f"Total time:          {total_time_seconds:.1f}s ({total_time_seconds/60:.1f}min)")
    print(f"\nSequence Recovery:   {summary['sequence_recovery_mean']:.4f}")
    print(f"Perplexity:          {summary['perplexity_mean']:.2f}")

    if 'rmsd_mean' in summary:
        print(f"\n3D Structure Metrics (argmax baseline):")
        print(f"  RMSD:     {summary['rmsd_mean']:.2f} Å")
        print(f"  TM-score: {summary['tm_score_mean']:.4f}")
        print(f"  pLDDT:    {summary['plddt_mean']:.4f}")

    if 'upper_bound_tm_mean' in summary:
        print(f"\nUpper Bound (ESMFold native seq vs crystal):")
        print(f"  TM-score: {summary['upper_bound_tm_mean']:.4f}")
        print(f"  RMSD:     {summary['upper_bound_rmsd_mean']:.2f} Å")
        print(f"  Model as % of upper bound: {summary['model_pct_of_ub']:.1f}%")

    if 'refined_tm_score_mean' in summary:
        print(f"\nRefinement Results:")
        print(f"  Refined RMSD:     {summary['refined_rmsd_mean']:.2f} Å")
        print(f"  Refined TM-score: {summary['refined_tm_score_mean']:.4f}")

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

    print("="*60 + "\n")
    return summary, detailed_results