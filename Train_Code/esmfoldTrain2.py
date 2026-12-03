'''
  total_loss = seq_weight * label_smoothing_CE
        + struct_weight * structural_proxy_loss        <- every step (fast)
        + repetition_weight * repetition_penalty       <- every step (fast)
        + diversity_weight * diversity_penalty         <- every step (fast)
        + contact_weight * contact_map_loss            <- every step (fast)
        + gumbel_struct_weight * gumbel_rmsd_loss       <- every N steps (slow, now differentiable)

  How the Gumbel-ESMFold signal trains the model:
    1. GNN predicts log_probs for a sequence
    2. Gumbel-Softmax -> soft one-hot -> projected into ESMFold fp16 embedding space
    3. ESMFold forward (GPU fp16, gradient-checkpointed) -> predicted 3D coords
    4. Per-residue RMSD computed between predicted and reference coords
    5. High-RMSD residues get higher weight in the loss
    6. GNN is penalised more for residues where its sequence choice
       led to bad structure -> gradients flow cleanly through the RMSD -> GNN
       (ESMFold's own weights are frozen and never updated, but its
       activations stay in the autograd graph so the gradient can pass through)

  NOTE on sequence conditioning:
    The model's forward() no longer takes the ground-truth sequence as an
    input — see Model_code/proteinGNN.py for the sequence-free, soft-
    autoregressive decoder. x_tokens is still used here as the TARGET for
    every loss that needs to score the prediction against ground truth
    (label-smoothed CE, accuracy, sequence recovery in eval) — only the
    model's input path has had the ground-truth sequence removed.
'''

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from pathlib import Path
import gc
import traceback

from Train_Code.trainingLogger import TrainingLogger
from Model_code.dataLoader2 import UNK_IDX
from Evaluation_Code.esmfoldWrapper import esmfold_predictor
from Train_Code.trainLosses import (
    label_smoothing_loss, repetition_penalty_loss, diversity_penalty_loss,
    contact_map_loss, structural_loss_from_coords, gumbel_esmfold_loss
)


def train_with_differentiable_structure_loss(
        model, dataloader, num_steps=1000, lr=1e-4, device="cpu",
        print_every=100, accum_steps=4, save_dir="New_Models",
        warmup_steps=1000, max_batch_size=2,
        seq_weight=0.7, struct_weight=0.3, repetition_weight=0.1,
        diversity_weight=0.05, contact_weight=0.2, label_smoothing=0.1,
        gumbel_struct_weight=0.2, gumbel_every=1, gumbel_tau=1.0,
        use_cosine_schedule=True, eval_structure_every=200, use_amp=True,
        use_gumbel_checkpoint=True):

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    model.to(device)
    model.train()

    # ESMFold in fp16 on GPU — ~7 GiB, leaving ~8 GiB for GNN + activations
    print("About to load ESMFold...", flush=True)
    esmfold = esmfold_predictor(device=str(device))
    print("ESMFold loaded successfully.", flush=True)
    logger  = TrainingLogger(save_dir=save_dir)
    # requires_grad already False from esmfold_predictor.__init__

    optimizer = Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)

    scheduler = None
    if use_cosine_schedule:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=1000, T_mult=2, eta_min=lr * 0.1)

    scaler = torch.amp.GradScaler() if (use_amp and device.type == 'cuda') else None

    step = 0
    acc_metrics = {k: 0.0 for k in [
        'seq_loss', 'struct_loss', 'rep_loss', 'div_loss',
        'contact_loss', 'gumbel_rmsd',
        'hard_residue_mean', 'hard_residue_max'
    ]}
    acc_count = 0
    failed_steps = 0
    current_batch_size = max_batch_size
    current_gumbel_every = gumbel_every
    # Cooldown counter, NOT tied to `step`. The old `step % current_gumbel_every
    # == 0` check was always True while step stayed at 0 across OOM retries
    # (0 mod anything is 0) — so escalating current_gumbel_every had zero
    # effect on whether the expensive gumbel path re-ran on the very next
    # retry. This counter is set explicitly on OOM and counted down only on
    # successfully-completed steps, so it actually enforces a real gap.
    gumbel_cooldown = 0

    print(f"Training structure-aware model for {num_steps} steps...")
    print(f"Device: {device}, AMP: {use_amp and device.type == 'cuda'}")
    print(f"Weights - Seq: {seq_weight}, Struct: {struct_weight}, "
          f"Rep: {repetition_weight}, Div: {diversity_weight}, Contact: {contact_weight}")
    print(f"Gumbel-ESMFold weight: {gumbel_struct_weight}, called every {current_gumbel_every} steps, "
          f"checkpointed: {use_gumbel_checkpoint}")
    print(f"Save directory: {save_dir}\n")

    while step < num_steps:
        try:
            batch = next(dataloader)

            # Unwrap (batch, names) tuple if include_names=True
            if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[0], tuple):
                batch, _ = batch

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
        except StopIteration:
            dataloader.reset()
            continue

        bs = min(x_tokens.shape[0], current_batch_size)
        x_tokens       = x_tokens[:bs].to(device)
        coords         = coords[:bs].to(device)
        mask           = mask[:bs].to(device)
        residue_idx    = residue_idx[:bs]
        chain_encoding = chain_encoding[:bs]
        B, L = x_tokens.shape

        if mask.sum() == 0 or (x_tokens == UNK_IDX).all():
            continue
        if coords.dim() == 3:
            coords = coords.unsqueeze(2)
        if torch.isnan(coords).any() or torch.isinf(coords).any():
            coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

        run_gumbel = (gumbel_cooldown <= 0) and (gumbel_struct_weight > 0)

        try:
            with torch.amp.autocast('cuda', enabled=(use_amp and device.type == 'cuda')):
                # NOTE: x_tokens is intentionally NOT passed in here. The
                # model never sees the ground-truth sequence; it decodes
                # autoregressively, feeding back its own soft predicted
                # embeddings. x_tokens below is used only as the TARGET
                # for the losses that need to score the prediction.
                log_probs = model(coords, mask, residue_idx, chain_encoding)

                # ── Standard per-step losses ──────────────────────────────────
                seq_loss   = label_smoothing_loss(log_probs, x_tokens, mask, smoothing=label_smoothing)

                struct_loss = structural_loss_from_coords(log_probs, coords, mask)
                rep_loss    = repetition_penalty_loss(log_probs, mask)
                div_loss    = diversity_penalty_loss(log_probs, mask)
                c_loss      = contact_map_loss(log_probs, coords, mask)

                total_loss = (seq_weight        * seq_loss +
                              struct_weight      * struct_loss +
                              repetition_weight  * rep_loss +
                              diversity_weight   * div_loss +
                              contact_weight     * c_loss)

                # ── Gumbel-ESMFold loss (differentiable structural signal) ────
                #
                # ESMFold runs in fp16 on GPU — no CPU transfers needed.
                # Gradients now flow from the RMSD back through ESMFold's
                # activations into the GNN's log_probs (ESMFold's own weights
                # stay frozen — requires_grad=False, set once at load time).
                # per_residue_rmsd is still detached and used to reweight the
                # loss: residues where ESMFold predicts bad structure get
                # penalised more, steering the GNN to fix structurally
                # important positions.
                #
                gumbel_rmsd_loss = torch.tensor(0.0, device=device)
                per_residue_rmsd = torch.zeros(B, L, device=device)

                if run_gumbel:
                    try:
                        gumbel_loss, per_residue_rmsd = gumbel_esmfold_loss(
                            log_probs, coords, mask,
                            esmfold_model=esmfold.model,
                            tau=gumbel_tau,
                            use_esmfold_reference=False,
                            true_tokens=x_tokens,
                            use_checkpoint=use_gumbel_checkpoint,
                        )

                        if torch.isfinite(gumbel_loss):
                            total_loss = total_loss + gumbel_struct_weight * gumbel_loss
                            gumbel_rmsd_loss = gumbel_loss  # just for logging
                        else:
                            print(f"  [Step {step}] Gumbel loss was NaN/Inf, skipping")
                            gumbel_rmsd_loss = torch.tensor(0.0, device=device)
                            per_residue_rmsd = torch.zeros(B, L, device=device)

                    except Exception as e:
                        print(f"  [Step {step}] Gumbel-ESMFold failed: {e}")
                        is_oom = "out of memory" in str(e).lower()
                        gumbel_rmsd_loss = torch.tensor(0.0, device=device)
                        per_residue_rmsd = torch.zeros(B, L, device=device)
                        # Same leak risk as the outer handler below: e's
                        # traceback pins the ESMFold forward/backward
                        # intermediates alive until this frame's locals are
                        # cleared, so empty_cache() alone won't reclaim them.
                        traceback.clear_frames(e.__traceback__)
                        e = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        if is_oom:
                            current_gumbel_every = min(current_gumbel_every * 2, 100)
                            gumbel_cooldown = current_gumbel_every
                            print(f"  [Step {step}] OOM in gumbel path — "
                                  f"gumbel_every -> {current_gumbel_every}, "
                                  f"skipping gumbel for the next {current_gumbel_every} completed steps")

            # Log hard residue stats
            if run_gumbel and per_residue_rmsd[mask > 0].numel() > 0:
                acc_metrics['hard_residue_mean'] += per_residue_rmsd[mask > 0].mean().item()
                acc_metrics['hard_residue_max']  += per_residue_rmsd[mask > 0].max().item()

            if torch.isnan(total_loss):
                print(f"NaN loss at step {step}, skipping...")
                failed_steps += 1
                torch.cuda.empty_cache()
                continue

            loss = total_loss / accum_steps
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            acc_metrics['seq_loss']       += seq_loss.item()
            acc_metrics['struct_loss']     += struct_loss.item()
            acc_metrics['rep_loss']        += rep_loss.item()
            acc_metrics['div_loss']        += div_loss.item()
            acc_metrics['contact_loss']    += c_loss.item()
            acc_metrics['gumbel_rmsd']     += gumbel_rmsd_loss.item()
            acc_count  += 1
            step       += 1
            failed_steps = 0
            gumbel_cooldown = max(0, gumbel_cooldown - 1)

            del log_probs, seq_loss, struct_loss, rep_loss
            del div_loss, c_loss, total_loss, loss, gumbel_rmsd_loss, per_residue_rmsd
            del x_tokens, coords, mask, residue_idx, chain_encoding
            torch.cuda.empty_cache()

            if step % accum_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

                if step < warmup_steps:
                    lr_scale = min(1.0, float(step) / float(warmup_steps))
                    for pg in optimizer.param_groups:
                        pg['lr'] = lr * lr_scale
                elif scheduler is not None:
                    scheduler.step()

            if step % print_every == 0 and acc_count > 0:
                avgs = {k: v / acc_count for k, v in acc_metrics.items()}
                print(f"[Step {step}/{num_steps}] LR: {optimizer.param_groups[0]['lr']:.2e}")
                print(f"  SeqLoss: {avgs['seq_loss']:.4f}")
                print(f"  Struct: {avgs['struct_loss']:.4f} | Contact: {avgs['contact_loss']:.4f}")
                print(f"  Rep: {avgs['rep_loss']:.4f} | Div: {avgs['div_loss']:.4f}")
                print(f"  Gumbel-ESMFold RMSD: {avgs['gumbel_rmsd']:.4f}  (every {current_gumbel_every} steps)")
                print(f"  Hard Residue RMSD — Mean: {avgs['hard_residue_mean']:.4f} | Max: {avgs['hard_residue_max']:.4f}")

                # ── logging ──────────────────────────────────────────────────
                logger.log(step, avgs, lr=optimizer.param_groups[0]['lr'])
                logger.save()

                acc_metrics = {k: 0.0 for k in acc_metrics}
                acc_count   = 0
                gc.collect()
                torch.cuda.empty_cache()

            if step % eval_structure_every == 0 and step > 0:
                _run_eval(model, dataloader, esmfold, device, logger=logger, step=step)

            if step % (print_every * 10) == 0 and step > 0:
                ckpt = str(Path(save_dir) / f"struct_aware_step{step}.pt")
                torch.save({
                    'step': step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                }, ckpt)
                print(f"Checkpoint saved to {ckpt}")

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\nOOM at step {step}")
                current_batch_size = max(1, current_batch_size // 2)
                current_gumbel_every = min(current_gumbel_every * 2, 100)
                gumbel_cooldown = current_gumbel_every
                print(f"  Reduced batch to {current_batch_size}, gumbel_every -> {current_gumbel_every}, "
                      f"skipping gumbel for the next {current_gumbel_every} completed steps")
                failed_steps += 1
                # e.__traceback__ pins every stack frame from the point of
                # failure alive — including all the large CUDA tensors that
                # were local variables in those frames (log_probs, h_V, h_E,
                # ESMFold intermediates, etc.). gc.collect()/empty_cache()
                # can't free anything still referenced this way, so without
                # clearing the traceback first, every failed retry leaks
                # more VRAM permanently until even trivial allocations fail.
                traceback.clear_frames(e.__traceback__)
                e = None
                torch.cuda.empty_cache()
                gc.collect()
            else:
                print(f"Error at step {step}: {e}")
                failed_steps += 1
            if failed_steps > 10:
                print("Too many consecutive failures, stopping.")
                break

    final_path = str(Path(save_dir) / "struct_aware_final.pt")
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
    }, final_path)
    print(f"\nTraining complete, saved to {final_path}")


def _run_eval(model, dataloader, esmfold, device, logger=None, step=0):
    print("  [ESMFold Evaluation]")
    model.eval()
    with torch.no_grad():
        eval_batch = next(dataloader)

        # Handle (batch, names) tuple from include_names=True.
        # IMPORTANT: this unwrap must happen BEFORE the len() check below —
        # with include_names=True, next(dataloader) returns a 2-tuple
        # (batch, names), so checking len(eval_batch) first always sees 2
        # and incorrectly triggers the early return, regardless of the
        # actual batch contents.
        if isinstance(eval_batch, tuple) and len(eval_batch) == 2 and not isinstance(eval_batch[0], torch.Tensor):
            eval_batch, _ = eval_batch

        if len(eval_batch) < 3:
            model.train()
            return

        x_tokens = eval_batch[0][:1].to(device)
        coords   = eval_batch[1][:1].to(device)
        mask     = eval_batch[2][:1].to(device)

        if coords.dim() == 3:
            coords = coords.unsqueeze(2)

        B, L = x_tokens.shape
        res_idx   = torch.arange(L, device=device).unsqueeze(0)
        chain_enc = torch.zeros(B, L, dtype=torch.long, device=device)

        # x_tokens not passed to the model — used only below as ground truth
        # for sequence-recovery scoring.
        log_probs   = model(coords, mask, res_idx, chain_enc)
        pred_tokens = torch.argmax(log_probs, dim=-1)[0]

        seq_len  = int(mask[0].sum().item())
        pred_seq = esmfold.indices_to_sequence(pred_tokens[:seq_len])
        true_seq = esmfold.indices_to_sequence(x_tokens[0, :seq_len])

        # Sequence recovery
        true_tokens_valid = x_tokens[0, :seq_len]
        pred_tokens_valid = pred_tokens[:seq_len]
        seq_recovery = (pred_tokens_valid == true_tokens_valid).float().mean().item()

        print(f"    Predicted (full, len={len(pred_seq)}): {pred_seq}")
        print(f"    True      (full, len={len(true_seq)}): {true_seq}")
        print(f"    Seq Recovery: {seq_recovery:.4f}")

        eval_metrics = {'seq_recovery': seq_recovery}

        if len(pred_seq) >= 10:
            max_repeat, cur = 1, 1
            for i in range(1, len(pred_seq)):
                if pred_seq[i] == pred_seq[i - 1]:
                    cur += 1
                    max_repeat = max(max_repeat, cur)
                else:
                    cur = 1

            pred_coords, pred_plddt = esmfold.predict_structure(pred_seq)
            if pred_coords is not None and pred_plddt is not None:
                plddt_mean = pred_plddt.mean().item()
                print(f"    pLDDT: {plddt_mean:.1f} | MaxRepeat: {max_repeat} | "
                      f"Unique: {len(set(pred_seq))}/{len(pred_seq)}")

                # RMSD vs crystal coords
                pred_ca = pred_coords[:, 1, :].cpu()
                crystal_ca = coords[0, :seq_len, 1, :].cpu()
                min_len = min(pred_ca.shape[0], seq_len)
                pred_ca = pred_ca[:min_len]
                crystal_ca = crystal_ca[:min_len]

                # Kabsch RMSD
                pred_c = pred_ca - pred_ca.mean(dim=0, keepdim=True)
                true_c = crystal_ca - crystal_ca.mean(dim=0, keepdim=True)
                H = (pred_c.T @ true_c).float().cpu()
                U, S, Vt = torch.linalg.svd(H)
                d = torch.linalg.det(Vt.T @ U.T).item()
                sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d]))
                R = Vt.T @ sign_matrix @ U.T
                pred_aligned = pred_c @ R.T
                rmsd = torch.sqrt(((pred_aligned - true_c) ** 2).sum(dim=-1).mean()).item()

                # TM-score
                L_ref = min_len
                d0 = max(0.5, 1.24 * (L_ref - 15) ** (1/3) - 1.8) if L_ref > 15 else 0.5
                dists = torch.norm(pred_aligned - true_c, dim=-1)
                tm = (1 / (1 + (dists / d0) ** 2)).mean().item()

                # Upper bound: ESMFold(true_seq) vs crystal
                true_coords_esm, _ = esmfold.predict_structure(true_seq)
                ub_tm, ub_rmsd = None, None
                if true_coords_esm is not None:
                    ub_ca = true_coords_esm[:, 1, :].cpu()
                    ub_len = min(ub_ca.shape[0], seq_len)
                    ub_ca = ub_ca[:ub_len]
                    ub_crystal = crystal_ca[:ub_len]
                    ub_c = ub_ca - ub_ca.mean(dim=0, keepdim=True)
                    ub_true_c = ub_crystal - ub_crystal.mean(dim=0, keepdim=True)
                    H2 = (ub_c.T @ ub_true_c).float()
                    U2, S2, Vt2 = torch.linalg.svd(H2)
                    d2 = torch.linalg.det(Vt2.T @ U2.T).item()
                    sm2 = torch.diag(torch.tensor([1.0, 1.0, d2]))
                    R2 = Vt2.T @ sm2 @ U2.T
                    ub_aligned = ub_c @ R2.T
                    ub_rmsd = torch.sqrt(((ub_aligned - ub_true_c) ** 2).sum(dim=-1).mean()).item()
                    ub_dists = torch.norm(ub_aligned - ub_true_c, dim=-1)
                    ub_tm = (1 / (1 + (ub_dists / d0) ** 2)).mean().item()

                print(f"    RMSD: {rmsd:.2f}Å | TM: {tm:.4f}")
                if ub_tm is not None:
                    print(f"    Upper bound — RMSD: {ub_rmsd:.2f}Å | TM: {ub_tm:.4f} "
                          f"| Model as % of UB: {tm/ub_tm*100:.1f}%")

                eval_metrics.update({
                    'eval_rmsd': rmsd,
                    'eval_tm': tm,
                    'eval_plddt': plddt_mean,
                    'eval_ub_tm': ub_tm if ub_tm is not None else 0.0,
                    'eval_ub_rmsd': ub_rmsd if ub_rmsd is not None else 0.0,
                })

        if logger is not None:
            logger.log_eval(step, eval_metrics)
            logger.save()

    model.train()