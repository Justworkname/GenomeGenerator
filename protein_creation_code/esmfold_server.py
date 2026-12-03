"""
esmfold_server.py
-----------------
Flask server exposing two prediction endpoints:

  POST /predict
      ESMFold: sequence → 3D coordinates
      Body:    { "sequence": "ACDEF..." }
      Returns: { "residues": [ { "letter", "three", "ca", "c", "n", "o", "plddt" }, ... ] }

  POST /predict_sequence
      AdvancedProteinGraphNet: coordinates → predicted amino acid sequence
      Body:    { "residues": [ { "ca": [x,y,z], "c": [x,y,z], "n": [x,y,z], "o": [x,y,z] }, ... ] }
              ("o" is optional — estimated from N, Cα, C if missing, same as your dataloader)
      Returns: { "sequence": "ACDEF...",
                 "residues": [ { "letter", "three", "log_prob", "confidence", "probs" }, ... ] }

HOW TO RUN:
  source venv_esmfold/bin/activate
  python esmfold_server.py
  xdg-open protein_viewer.html

Listens on http://localhost:5000
"""

import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np

# ── ESMFold predictor ─────────────────────────────────────────────────────────
from Evaluation_Code.esmfoldWrapper import esmfold_predictor

# ── Your GNN — adjust paths if files are in subdirectories ───────────────────
from Model_code.proteinGNN import AdvancedProteinGraphNet
from Model_code.dataLoader2 import (
    idx_to_aa, UNK_IDX, estimate_oxygen_position, THREE_TO_ONE
)

ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}
 
# ── Model config — must exactly match your checkpoint ────────────────────────
MODEL_CONFIG = dict(
    num_letters=21, node_features=64, edge_features=64,
    hidden_dim=64, num_encoder_layers=2, num_decoder_layers=2,
    vocab=21, k_neighbors=20, augment_eps=0.0,  # no augmentation at inference
    dropout=0.1, use_local_frame=True,
)
CHECKPOINT_PATH = "struct_aware_step48500.pt"
 
# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, origins=["http://localhost:*", "http://127.0.0.1:*", "null"])
 
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
 
# ── Load ESMFold ──────────────────────────────────────────────────────────────
print("Loading ESMFold...")
esmfold = esmfold_predictor(device=device)
print("ESMFold ready.")
 
# ── Load GNN ──────────────────────────────────────────────────────────────────
print("Loading AdvancedProteinGraphNet...")
gnn_model = AdvancedProteinGraphNet(**MODEL_CONFIG)
try:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        gnn_model.load_state_dict(checkpoint["model_state_dict"])
        print(f"  Loaded from step {checkpoint.get('step', 'unknown')}")
    else:
        gnn_model.load_state_dict(checkpoint)
        print("  Loaded model weights")
except FileNotFoundError:
    print(f"  WARNING: checkpoint not found at {CHECKPOINT_PATH} — predictions will be random")
 
gnn_model.eval()
gnn_model.to(device)
print(f"GNN ready  ({sum(p.numel() for p in gnn_model.parameters()):,} params)\n")


# ════════════════════════════════════════════════════════════════
#  TIMING HELPER
#  CUDA kernels launch asynchronously, so a wall-clock read on its own
#  can under-report GPU work still in flight. torch.cuda.synchronize()
#  blocks until everything queued on the GPU has actually finished
#  before we stop the clock, so latency numbers reported here reflect
#  real elapsed time rather than just kernel-launch overhead.
# ════════════════════════════════════════════════════════════════
def _tick():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()
 
 
# ════════════════════════════════════════════════════════════════
#  HELPER: build GNN input tensors from viewer residue list
# ════════════════════════════════════════════════════════════════
def build_gnn_inputs(residue_list):
    """
    Converts [ { n, ca, c, o? }, ... ] into the six tensors
    AdvancedProteinGraphNet.forward() expects, all shaped [1, L, ...].
 
    Backbone atom order in X:  0=N  1=Cα  2=C  3=O
    Matches load_chain() in your dataLoader2.py exactly.
    """
    L = len(residue_list)
    coords = np.zeros((L, 4, 3), dtype=np.float32)
 
    for i, r in enumerate(residue_list):
        N  = np.array(r["n"],  dtype=np.float32)
        CA = np.array(r["ca"], dtype=np.float32)
        C  = np.array(r["c"],  dtype=np.float32)
 
        # Use provided O, or fall back to the same estimator used during training
        if r.get("o") is not None:
            O = np.array(r["o"], dtype=np.float32)
        else:
            O = estimate_oxygen_position(N, CA, C)
 
        coords[i, 0] = N
        coords[i, 1] = CA
        coords[i, 2] = C
        coords[i, 3] = O
 
    # [1, L, 4, 3]
    X = torch.tensor(coords).unsqueeze(0).to(device)
 
    # S: all UNK — we're predicting the sequence, not providing it
    S = torch.full((1, L), UNK_IDX, dtype=torch.long).to(device)
 
    # mask and chain_M: all 1s — every position is real, single chain
    mask    = torch.ones(1, L, dtype=torch.float32).to(device)
    chain_M = torch.ones(1, L, dtype=torch.float32).to(device)
 
    # residue_idx: 100 * chain_id + position, chain_id = 0
    residue_idx = torch.arange(L, dtype=torch.long).unsqueeze(0).to(device)
 
    # chain_encoding_all: all zeros (single chain)
    chain_encoding_all = torch.zeros(1, L, dtype=torch.long).to(device)
 
    return X, S, mask, chain_M, residue_idx, chain_encoding_all
 
 
# ════════════════════════════════════════════════════════════════
#  ENDPOINT 1: ESMFold  sequence → coordinates
# ════════════════════════════════════════════════════════════════
@app.route("/predict", methods=["POST"])
def predict():
    data     = request.get_json(force=True)
    sequence = data.get("sequence", "").strip().upper()
 
    if not sequence:
        return jsonify({"error": "No sequence provided."}), 400
 
    invalid = [ch for ch in sequence if ch not in "ACDEFGHIKLMNPQRSTVWY"]
    if invalid:
        return jsonify({"error": f"Invalid characters: {list(set(invalid))}"}), 400
    if len(sequence) > 400:
        return jsonify({"error": "Sequence too long (max 400 residues)."}), 400
 
    t0 = _tick()
    coords, plddt = esmfold.predict_structure(sequence)
    t1 = _tick()
    latency_ms = round((t1 - t0) * 1000, 1)
    print(f"[/predict] {len(sequence)} residues in {latency_ms} ms ({device})")

    if coords is None:
        return jsonify({"error": "ESMFold prediction failed."}), 500
 
    coords_np = coords.cpu().float().numpy()
    residues  = []
    for i, letter in enumerate(sequence):
        def pos(idx):
            xyz = coords_np[i, idx]
            return [round(float(v), 3) for v in xyz]
        entry = {
            "letter": letter,
            "three":  ONE_TO_THREE.get(letter, "UNK"),
            "n":  pos(0), "ca": pos(1), "c": pos(2), "o": pos(3)
        }
        if plddt is not None:
            try: entry["plddt"] = round(float(plddt[i].cpu()), 2)
            except Exception: pass
        residues.append(entry)
 
    return jsonify({
        "residues": residues,
        "latency_ms": latency_ms,
        "device": device,
    })
 
 
# ════════════════════════════════════════════════════════════════
#  ENDPOINT 2: GNN  coordinates → predicted sequence
# ════════════════════════════════════════════════════════════════
@app.route("/predict_sequence", methods=["POST"])
def predict_sequence():
    data         = request.get_json(force=True)
    residue_list = data.get("residues", [])
 
    if not residue_list:
        return jsonify({"error": "No residues provided."}), 400
    if len(residue_list) > 1000:
        return jsonify({"error": "Too many residues (max 1000)."}), 400
 
    # Validate required keys
    for i, r in enumerate(residue_list):
        for key in ("ca", "c", "n"):
            if key not in r or len(r[key]) != 3:
                return jsonify({"error": f"Residue {i+1} is missing '{key}'."}), 400
 
    try:
        t0 = _tick()

        X, S, mask, chain_M, residue_idx, chain_encoding_all = \
            build_gnn_inputs(residue_list)
 
        L = len(residue_list)
 
        # ── Autoregressive greedy decoding ───────────────────────────────────
        # The decoder is order-dependent: it uses already-predicted tokens as
        # context for later positions. Feeding all-UNK collapses to the prior.
        # Fix: decode left-to-right, feeding each greedy prediction back in.
        #
        # We run the full forward pass once per position, masking out future
        # tokens. This matches how ProteinMPNN-style models are meant to be
        # used at inference time.
 
        S_running = torch.full((1, L), UNK_IDX, dtype=torch.long).to(device)
        log_probs_all = np.zeros((L, 21), dtype=np.float32)
 
        with torch.no_grad():
            for pos in range(L):
                log_probs = gnn_model(
                    X, S_running, mask, chain_M,
                    residue_idx, chain_encoding_all
                )
                # Shape: [1, L, 21]
                # Greedily pick the best token for current position
                pred_idx = int(torch.argmax(log_probs[0, pos]))
                log_probs_all[pos] = log_probs[0, pos].cpu().numpy()
                # Feed prediction back as context for next positions
                S_running[0, pos] = pred_idx

        t1 = _tick()
        latency_ms = round((t1 - t0) * 1000, 1)
        print(f"[/predict_sequence] {L} residues in {latency_ms} ms ({device})")

        probs_np = np.exp(log_probs_all)
 
        out_residues     = []
        sequence_letters = []
 
        for i in range(L):
            pred_idx   = int(np.argmax(log_probs_all[i]))
            pred_three = idx_to_aa.get(pred_idx, "UNK")
            pred_one   = THREE_TO_ONE.get(pred_three, "X")
            log_prob   = float(log_probs_all[i, pred_idx])
            confidence = float(probs_np[i, pred_idx])
 
            sequence_letters.append(pred_one)
            out_residues.append({
                "letter":     pred_one,
                "three":      pred_three,
                "log_prob":   round(log_prob,   4),
                "confidence": round(confidence, 4),
                "probs": {
                    THREE_TO_ONE.get(idx_to_aa.get(j, "UNK"), "X"): round(float(probs_np[i, j]), 4)
                    for j in range(21)
                    if idx_to_aa.get(j, "UNK") != "UNK"
                }
            })
 
        return jsonify({
            "sequence": "".join(sequence_letters),
            "residues": out_residues,
            "latency_ms": latency_ms,
            "device": device,
        })
 
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500
 
 
# ════════════════════════════════════════════════════════════════
#  HEALTH CHECK
# ════════════════════════════════════════════════════════════════
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":    "ok",
        "device":    device,
        "esmfold":   True,
        "gnn_model": True,
    })
 
 
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)