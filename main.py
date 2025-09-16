import torch
from ditModel1 import DiffusionTransformer
from noiseScheduler import DiscreteNoiseSchedule
from dataLoader import get_dataloader
from train import train
from evaluate import evaluate

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Config
    # might add some way to change it in the command prompt
    seq_len = 1000
    dim = 512
    depth = 6
    timesteps = 1000
    batch_size = 8
    # Build model
    model = DiffusionTransformer(seq_len=seq_len, dim=dim, depth=depth).to(device)
    # Add noise
    noise_schedule = DiscreteNoiseSchedule(timesteps=timesteps)
    # Data loader
    dataloader = get_dataloader(seq_len=seq_len, batch_size=batch_size)
    # Train
    train(model, noise_schedule, dataloader, num_steps=101, device=device)
    # Evaluate
    evaluate(model, dataloader, noise_schedule, num_batches=50, device=device)

if __name__ == "__main__":
    main()
