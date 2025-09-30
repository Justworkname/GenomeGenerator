# source geneVenv/bin/activate
import argparse
import torch
from ditModel1 import DiffusionTransformer
#from noiseScheduler import DiscreteNoiseSchedule
from dataLoader import get_dataloader
from train import train
from trainNoiseless import train_with_seed, train_chain
from evaluate import evaluate, evaluate_chain

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_name", type=str, default="diffusion_model.pt",
                        help="Filename for saving the trained model")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Config
    # might add some way to change it in the command prompt
    seq_len = 1000
    dim = 512
    depth = 6
    timesteps = 1000
    batch_size = 2
    # Build model
    model = DiffusionTransformer(seq_len=seq_len, dim=dim, depth=depth).to(device)
    # Add noise
    #noise_schedule = DiscreteNoiseSchedule(timesteps=timesteps)
    # Data loader
    dataloader = get_dataloader(seq_len=seq_len, batch_size=batch_size)
    # Train
    #train(model, noise_schedule, dataloader, num_steps=1200, device=device)
    #train_with_seed(model, dataloader, num_steps=20000, device=device, save_path=args.save_name, start_fraction=0.5, min_fraction=0.05, warmup_steps=10000)
    train_chain(model, dataloader, lr=1e-5, hard_weight=0.1, num_steps=2000, device=device, save_path=args.save_name, seed_n=3, num_passes=5, num_stack=4)
    # Evaluate
    # evaluate(model, dataloader, num_batches=50, device=device)
    evaluate_chain(model, dataloader, num_batches=50, seed_n=3, num_passes=20, device=device)

if __name__ == "__main__":
    main()
