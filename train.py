import torch
import torch.nn.functional as F
from torch.optim import Adam
from dataLoader import zero_start_coords, UNK_IDX

def tokens_to_onehot(seq: torch.Tensor, num_classes: int = 21) -> torch.Tensor:
    """Convert [B, L] token indices to one-hot encoding [B, L, num_classes]."""
    onehot = F.one_hot(seq, num_classes=num_classes).float()
    return onehot

def train(model, noise_schedule, dataloader, num_steps=1000,step_size=100, lr=1e-4, save_path="diffusion_model.pt", device="cpu"):
    """
    Trains the Diffusion Transformer model.

    Args:
        model: DiffusionTransformer
        noise_schedule: DiscreteNoiseSchedule
        dataloader: generator yielding (tokens, coords)
        num_steps: total optimization steps
        lr: learning rate
        save_path: where to save the model
        device: "cpu" or "cuda"
    """
    optimizer = Adam(model.parameters(), lr=lr)
    model.to(device)
    model.train()

    for step in range(num_steps):
        # ------------------------
        # Load batch
        # ------------------------
        x_tokens, coords = next(dataloader)
        x_tokens, coords = x_tokens.to(device), coords.to(device)
        coords = zero_start_coords(coords)
        B, L = x_tokens.shape

        # ------------------------
        # Sample timestep per sequence
        # ------------------------
        t = torch.randint(0, noise_schedule.timesteps, (B,), device=device)

        # ------------------------
        # Corrupt sequences according to schedule
        # ------------------------
        x_noisy = noise_schedule.corruption_step(x_tokens, t)
        x_noisy_onehot = tokens_to_onehot(x_noisy, num_classes=21)
        # noise scheduling weirdly helps even though I do not want it to. Working on it.

        # ------------------------
        # Forward pass
        # ------------------------
        logits = model(x_noisy_onehot, coords, t)  # [B, L, 21]

        # ------------------------
        # Compute loss (ignore UNK)
        # ------------------------
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), x_tokens.view(-1), ignore_index=UNK_IDX)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % step_size == 0:
            print(f"[Step {step}/{num_steps}] Loss: {loss.item():.6f}")

    # Save model
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
