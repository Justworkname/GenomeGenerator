import torch
from transformers import EsmForProteinFolding, EsmTokenizer

# Load model and tokenizer once (reusable)
tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
model.eval()  # Set to evaluation mode

def predict_structure(sequence):
    """
    Predict protein structure from amino acid sequence using ESMFold.

    Args:
        sequence (str): Amino acid sequence (single-letter codes).

    Returns:
        coords (torch.Tensor): Tensor of predicted atom coordinates (num_residues, num_atoms, 3)
        plddt (torch.Tensor): Per-residue confidence scores
    """
    # Tokenize sequence
    inputs = tokenizer(sequence, return_tensors="pt", add_special_tokens=False).to("cpu")

    # Run model
    with torch.no_grad():
        outputs = model(**inputs)

    # Extract atom coordinates
    coords = outputs.positions[0]  # shape: (num_residues, num_atoms, 3)

    # Extract per-residue confidence scores
    plddt = outputs.plddt[0]  # shape: (num_residues,)

    return coords, plddt


# Example usage
if __name__ == "__main__":
    sequence = "MKTAYIAKQRQISFVKSHFSRQDILDGKTLKALD"
    coords, plddt = predict_structure(sequence)
    print("Coordinates shape:", coords.shape)
    print("pLDDT shape:", plddt.shape)
    print("First residue coordinates:", coords[0])
    print("First residue pLDDT:", plddt[0])
