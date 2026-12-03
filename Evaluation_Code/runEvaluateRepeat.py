'''
################        IMPORTANT           ################
TO RUN THE CODE, USE -----> python3 -m Evaluation_Code.runEvaluateRepeat
Keep sequence length >= 10, otherwise esmfold will become 
innnacurate and code will not try to refine the sequence

Summary of Code:

This file is designated for calling the other functions and to allow ease of variable adjustments for evaluation.

Summary of Evaluation:

The full code is designed to run the "model" defined in this file, make a sequence prediction, then the code iteritevly 
refines the code using esmFold to find the best possible amino acid in that position assuming that the other amino acids
remain the same. This is better explain in the paper explain at [INSERT PAPER LINK HERE]. The code will then produce
a json file with the inital sequence, predicted sequence, and reined sequence. This is so that I could generate more graphs
without changing the predictions, or having to re run the model. 

Limitations:

This code takes a while to run, start with a small amount of samples and passes, additonally the code is designed to run on a GPU,
however this causes memory problems when there is too large of a batch or sequence length, so it is recommended tho keep the 
variables as is until you have a better understanding of the code and how the variables affect the runtime and memory usage.
'''

import torch
import sys


from Model_code.proteinGNN import AdvancedProteinGraphNet
from Model_code.Pdbdataloader import DataLoaderWrapper
from Evaluation_Code.evaluateModelRepeat import evaluate_model

if __name__ == "__main__":

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Evaluation Variables - IT IS RECOMENDED TO ONLY CHANGE NUM_PASSES, TEMPERATURE, AND NUM_SAMPLES
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    checkpoint_path = "Pretrained/struct_aware_step29600.pt"
    seq_len = 128
    num_samples = 200
    use_refinement = True
    max_refinement_iterations = 20
    refinement_threshold = 0.5
    num_passes = 2
    num_attempts = 1
    save_results = True
    create_plots = True
    output_dir = "outputs_unsure"

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Model setup - DO NOT CHANGES THESE VALUES IF USING PRETRAINED MODEL
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

    #model = AdvancedProteinGraphNet(
    #    num_letters=21, node_features=64, edge_features=64,
    #    hidden_dim=64, num_encoder_layers=2, num_decoder_layers=2,
    #    vocab=21, k_neighbors=20, augment_eps=0.0,
    #    dropout=0.0,
    #    use_local_frame=True
    #)
    model_config = dict(
        num_letters=21, node_features=128, edge_features=128,
        hidden_dim=128, num_encoder_layers=4, num_decoder_layers=4,
        vocab=21, k_neighbors=20, augment_eps=0.005, dropout=0.001,
        use_local_frame=True,
    )
    model = AdvancedProteinGraphNet(**model_config)

    print(f"Loading checkpoint: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded checkpoint from step {checkpoint.get('step', 'unknown')}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded model weights")
    except FileNotFoundError:
        print(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Data loader - IT IS NOT RECOMMENDED TO CHANGE THESE VALUES, BUT YOU MAY CHANGE MAX FILES AND BATCH SIZE IF YOU HAVE THE MEMORY, 
# AND SEQ LEN IF YOU MADE THE NECCESSARY CHANGES TO THE TRAINING MODEL
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

    dataloader = DataLoaderWrapper(
        seq_len=seq_len,
        batch_size=1,
        chunk_folder="evaluation_pdb",
        max_files=200,
        include_chain_info=True,
        include_names=True
    )

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Run evaluation - DO NOT REMOVE VARIABLE CALLS, BUT IF YOU SAW VARIABLES FROM EVALUATE MODEL YOU WANTED TO CHANGE OR ADD, THIS IS WHERE YOU WOULD DO IT
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

    summary, detailed_results = evaluate_model(
        model=model,
        dataloader=dataloader,
        num_samples=num_samples,
        device=device,
        use_refinement=use_refinement,
        max_refinement_iterations=max_refinement_iterations,
        refinement_threshold=refinement_threshold,
        num_passes=num_passes,
        num_attempts=num_attempts,
        sampling_temperature=0.1,
        save_results=save_results,
        create_plots=create_plots,
        output_dir=output_dir,
    )