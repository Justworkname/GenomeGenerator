################        IMPORTANT           ################
# TO RUN: python3 -m Train_Code.runTrain2
# This command line helps if you are running into memory issues:
# export PYTORCH_ALLOC_CONF=expandable_segments:True
#
# Paths:
#   checkpoint_path   Path to pretrained model weights to load before training
#   save_dir          Folder where new checkpoints are saved during/after training
#   data_folder       Folder containing extracted protein JSON chunks

import sys
from pathlib import Path
import torch


from Model_code.Proteingnn2 import AdvancedProteinGraphNet
from Model_code.dataLoader2 import DataLoaderWrapper
from Train_Code.esmfoldTrain2 import train_with_differentiable_structure_loss

# Paths
checkpoint_path = "Pretrained/NA"
save_dir = "New_Models"
data_folder = "extracted_chunks"

# Model architecture
# model_config = dict(
#     num_letters=21, node_features=64, edge_features=64,
#     hidden_dim=64, num_encoder_layers=2, num_decoder_layers=2,
#     vocab=21, k_neighbors=20, augment_eps=0.05, dropout=0.1,
#     use_local_frame=True,
# )
model_config = dict(
    num_letters=21, node_features=128, edge_features=128,
    hidden_dim=128, num_encoder_layers=4, num_decoder_layers=4,
    vocab=21, k_neighbors=20, augment_eps=0.005, dropout=0.001,
    use_local_frame=True,
)
# Training Variables - if you have the memory try the higher sequences and batch sizes
num_steps = 60000
seq_len = 80
max_files = 12000
learning_rate = 1e-4
max_batch_size = 1  # limited by memory
accum_steps = 4  # ^
warmup_steps = 1000
print_every = 20
eval_every = 200
use_amp = True
use_cosine_schedule = True
use_gumbel_checkpoint = True  # gradient-checkpoint the ESMFold forward now that it's differentiable

# Weights, if you want to mess with the model, would recomend these first
seq_weight = 0
struct_weight = 1.0
repetition_weight = 0.2
diversity_weight = 0.2
contact_weight = 1.0
label_smoothing = 0.01

if __name__ == "__main__":

    model = AdvancedProteinGraphNet(**model_config)

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded checkpoint from step {checkpoint.get('step', 'unknown')}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded model weights")
    except FileNotFoundError:
        print(f"Checkpoint not found at {checkpoint_path}, starting new model")

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataloader = DataLoaderWrapper(
        seq_len=seq_len, batch_size=max_batch_size, chunk_folder=data_folder,
        max_files=max_files, include_chain_info=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    train_with_differentiable_structure_loss(
        model=model,
        dataloader=dataloader,
        num_steps=num_steps,
        lr=learning_rate,
        device=device,
        print_every=print_every,
        accum_steps=accum_steps,
        save_dir=save_dir,
        warmup_steps=warmup_steps,
        max_batch_size=max_batch_size,
        seq_weight=seq_weight,
        struct_weight=struct_weight,
        repetition_weight=repetition_weight,
        diversity_weight=diversity_weight,
        contact_weight=contact_weight,
        label_smoothing=label_smoothing,
        use_cosine_schedule=use_cosine_schedule,
        eval_structure_every=eval_every,
        use_amp=use_amp,
        use_gumbel_checkpoint=use_gumbel_checkpoint,
    )