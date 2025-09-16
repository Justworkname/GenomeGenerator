import torch
from dataLoader import aa_to_idx, UNK_IDX  # <-- import from dataLoader

class DiscreteNoiseSchedule:
    """
    Defines discrete noise schedule for sequence corruption.
    For each timestep t in [0..T]:
        - With probability p_mask[t] -> set token to UNK
        - With probability p_rand[t] -> replace with random amino acid
        - Else keep original
    """
    def __init__(self, timesteps: int = 1000, mask_start: float = 0.0, mask_end: float = 0.0,
                 rand_start: float = 0.0, rand_end: float = 0.0, device: str = "cpu"):
        self.timesteps = timesteps
        self.device = device
        # Store probabilities on the correct device
        self.p_mask = torch.linspace(mask_start, mask_end, timesteps, device=self.device)
        self.p_rand = torch.linspace(rand_start, rand_end, timesteps, device=self.device)

        # Number of tokens based on aa_to_idx
        self.num_tokens = len(aa_to_idx)

    def corruption_step(self, x0_indices: torch.Tensor, t) -> torch.Tensor:
        """
        Corrupt a batch of sequences at timestep t.
        x0_indices: [B, L] integer token indices
        t: int or [B] tensor of timesteps
        Returns: [B, L] corrupted token indices
        """
        B, L = x0_indices.shape
        device = x0_indices.device
        x_t = x0_indices.clone()

        # Make t a [B] tensor on the same device
        if isinstance(t, int):
            t = torch.full((B,), t, device=device, dtype=torch.long)
        else:
            t = t.to(device, dtype=torch.long)

        # Get per-sequence probabilities
        p_mask = self.p_mask.to(device)[t]  # [B]
        p_rand = self.p_rand.to(device)[t]  # [B]

        # Random uniform values
        rand = torch.rand((B, L), device=device)

        # Random replacement
        rand_replace_mask = rand < p_rand.unsqueeze(1)
        random_tokens = torch.randint(0, self.num_tokens, size=(B, L), device=device)
        x_t = torch.where(rand_replace_mask, random_tokens, x_t)

        # Masking (UNK)
        mask_mask = (rand >= p_rand.unsqueeze(1)) & (rand < (p_rand + p_mask).unsqueeze(1))
        x_t = torch.where(mask_mask, torch.full_like(x_t, UNK_IDX), x_t)

        return x_t
