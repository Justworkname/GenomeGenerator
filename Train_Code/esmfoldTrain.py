'''
  total_loss = seq_weight * label_smoothing_CE
        + struct_weight * structural_proxy_loss
        + repetition_weight * repetition_penalty
        + diversity_weight * diversity_penalty
        + contact_weight * contact_map_loss
'''

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from pathlib import Path
import gc

from Model_code.dataLoader2 import UNK_IDX
from Evaluation_Code.esmfoldWrapper import esmfold_predictor
from Train_Code.trainLosses import (
    label_smoothing_loss, repetition_penalty_loss, diversity_penalty_loss,
    contact_map_loss, structural_loss_from_coords
)

# Main train function

def train_with_differentiable_structure_loss(
        model, dataloader, num_steps=1000, lr=1e-4, device="cpu",
        print_every=100, accum_steps=4, save_dir="New_Models",
        warmup_steps=1000, max_batch_size=2,
        seq_weight=0.7, struct_weight=0.3, repetition_weight=0.1,
        diversity_weight=0.05, contact_weight=0.2, label_smoothing=0.1,
        use_cosine_schedule=True, eval_structure_every=200, use_amp=True):

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    model.to(device)
    model.train()

    esmfold = esmfold_predictor(device=device)
    optimizer = Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)

    scheduler = None
    if use_cosine_schedule:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=1000, T_mult=2, eta_min=lr * 0.1)

    scaler = torch.cuda.amp.GradScaler() if (use_amp and device.type == 'cuda') else None

    step = 0
    acc_metrics = {k: 0.0 for k in ['seq_loss', 'struct_loss', 'rep_loss', 'div_loss',
                                      'contact_loss', 'perplexity', 'seq_acc']}
    acc_count = 0
    failed_steps = 0
    current_batch_size = max_batch_size

    print(f"Training structure-aware model for {num_steps} steps...")
    print(f"Device: {device}, AMP: {use_amp and device.type == 'cuda'}")
    print(f"Weights - Seq: {seq_weight}, Struct: {struct_weight}, "
          f"Rep: {repetition_weight}, Div: {diversity_weight}, Contact: {contact_weight}")
    print(f"Save directory: {save_dir}\n")

    while step < num_steps:
        try:
            batch = next(dataloader)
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
        except StopIteration:
            dataloader.reset()
            continue

        bs = min(x_tokens.shape[0], current_batch_size)
        x_tokens = x_tokens[:bs].to(device)
        coords = coords[:bs].to(device)
        mask = mask[:bs].to(device)
        residue_idx = residue_idx[:bs]
        chain_encoding = chain_encoding[:bs]
        B, L = x_tokens.shape

        if mask.sum() == 0 or (x_tokens == UNK_IDX).all():
            continue
        if coords.dim() == 3:
            coords = coords.unsqueeze(2)
        if torch.isnan(coords).any() or torch.isinf(coords).any():
            coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

        try:
            with torch.amp.autocast('cuda', enabled=(use_amp and device.type == 'cuda')):
                log_probs = model(coords, x_tokens, mask, mask, residue_idx, chain_encoding)

                seq_loss = label_smoothing_loss(log_probs, x_tokens, mask, smoothing=label_smoothing)
                acc = ((torch.argmax(log_probs, -1) == x_tokens).float() * mask).sum() / (mask.sum() + 1e-8)
                perplexity = torch.exp(seq_loss)

                struct_loss = structural_loss_from_coords(log_probs, coords, mask)
                rep_loss = repetition_penalty_loss(log_probs, mask)
                div_loss = diversity_penalty_loss(log_probs, mask)
                c_loss = contact_map_loss(log_probs, coords, mask)

                total_loss = (seq_weight * seq_loss + struct_weight * struct_loss +
                              repetition_weight * rep_loss + diversity_weight * div_loss +
                              contact_weight * c_loss)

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

            acc_metrics['seq_loss'] += seq_loss.item()
            acc_metrics['struct_loss'] += struct_loss.item()
            acc_metrics['rep_loss'] += rep_loss.item()
            acc_metrics['div_loss'] += div_loss.item()
            acc_metrics['contact_loss'] += c_loss.item()
            acc_metrics['perplexity'] += perplexity.item()
            acc_metrics['seq_acc'] += acc.item()
            acc_count += 1
            step += 1
            failed_steps = 0

            del log_probs, seq_loss, acc, perplexity, struct_loss, rep_loss, div_loss, c_loss, total_loss, loss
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
                print(f"  SeqLoss: {avgs['seq_loss']:.4f} | Perplexity: {avgs['perplexity']:.2f} | Acc: {avgs['seq_acc']:.4f}")
                print(f"  Struct: {avgs['struct_loss']:.4f} | Contact: {avgs['contact_loss']:.4f}")
                print(f"  Rep: {avgs['rep_loss']:.4f} | Div: {avgs['div_loss']:.4f}")
                acc_metrics = {k: 0.0 for k in acc_metrics}
                acc_count = 0
                gc.collect()
                torch.cuda.empty_cache()

            if step % eval_structure_every == 0 and step > 0:
                _run_eval(model, dataloader, esmfold, device)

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
                failed_steps += 1
                torch.cuda.empty_cache()
                gc.collect()
            else:
                print(f"Error at step {step}: {e}")
                failed_steps += 1
            if failed_steps > 10:
                break


    final_path = str(Path(save_dir) / "struct_aware_final.pt")
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
    }, final_path)
    print(f"\nTraining complete, saved to {final_path}")


def _run_eval(model, dataloader, esmfold, device):
    print("  [ESMFold Evaluation]")
    model.eval()
    with torch.no_grad():
        eval_batch = next(dataloader)
        if len(eval_batch) < 3:
            model.train()
            return

        x_tokens = eval_batch[0][:1].to(device)
        coords = eval_batch[1][:1].to(device)
        mask = eval_batch[2][:1].to(device)

        if coords.dim() == 3:
            coords = coords.unsqueeze(2)

        B, L = x_tokens.shape
        res_idx = torch.arange(L, device=device).unsqueeze(0)
        chain_enc = torch.zeros(B, L, dtype=torch.long, device=device)

        log_probs = model(coords, x_tokens, mask, mask, res_idx, chain_enc)
        pred_tokens = torch.argmax(log_probs, dim=-1)[0]

        seq_len = int(mask[0].sum().item())
        pred_seq = esmfold.indices_to_sequence(pred_tokens[:seq_len])
        true_seq = esmfold.indices_to_sequence(x_tokens[0, :seq_len])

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
                print(f"    Predicted: {pred_seq[:40]}...")
                print(f"    True:      {true_seq[:40]}...")
                print(f"    pLDDT: {pred_plddt.mean().item():.1f} | "
                      f"MaxRepeat: {max_repeat} | "
                      f"Unique: {len(set(pred_seq))}/{len(pred_seq)}")

    model.train()