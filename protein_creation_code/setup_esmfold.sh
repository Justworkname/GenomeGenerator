#!/usr/bin/env bash
# =============================================================================
#  setup_esmfold_env.sh
#  Sets up a Python venv for the ESMFold server on Ubuntu with CUDA 12/13.
#
#  USAGE:
#    chmod +x setup_esmfold.sh
#    ./setup_esmfold_env.sh
#
#  BEFORE RUNNING:
#    1. Make sure you have Python 3.10 or 3.11 installed.
#       Check with: python3 --version
#       Install if needed: sudo apt install python3.11 python3.11-venv
#
#    2. Place your PyRosetta wheel (.whl file) in this same directory.
#       Download from: https://graylab.jhu.edu/download/PyRosetta4/archive/wheels/
#       Pick the linux_x86_64 + Python 3.10 or 3.11 build.
#       The filename will look like:
#         pyrosetta-2026.3+release...-cp311-cp311-linux_x86_64.whl
#
#    3. Run this script from your project root directory.
# =============================================================================

set -e  # exit immediately on any error

PYTHON=python3.11   # change to python3.10 if you're using 3.10
VENV_DIR=venv_esmfold

# ── 1. Create the venv ────────────────────────────────────────────────────────
echo "▸ Creating virtual environment at ./$VENV_DIR ..."
$PYTHON -m venv $VENV_DIR
source $VENV_DIR/bin/activate
echo "  ✓ Activated"

# ── 2. Upgrade pip/setuptools ─────────────────────────────────────────────────
echo ""
echo "▸ Upgrading pip and setuptools..."
pip install --upgrade pip setuptools wheel -q

# ── 3. PyTorch with CUDA 12.8 wheels ─────────────────────────────────────────
#    These are the newest stable CUDA 12 wheels and run fine under CUDA 13
#    drivers. CUDA drivers are backwards compatible.
echo ""
echo "▸ Installing PyTorch (CUDA 12.8 wheels — compatible with CUDA 13 drivers)..."
pip install torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128 -q
echo "  ✓ PyTorch installed"

# ── 4. Core scientific stack ──────────────────────────────────────────────────
echo ""
echo "▸ Installing core scientific packages..."
pip install -q \
    numpy==2.4.0 \
    scipy==1.17.0 \
    pandas==2.3.3 \
    matplotlib==3.10.8 \
    seaborn==0.13.2 \
    tqdm==4.67.1 \
    einops==0.8.2 \
    packaging==25.0 \
    requests==2.32.5 \
    pyyaml==6.0.3 \
    psutil==7.2.1
echo "  ✓ Core stack installed"

# ── 5. HuggingFace (needed for ESMFold model download) ───────────────────────
echo ""
echo "▸ Installing HuggingFace transformers and tokenizers..."
pip install -q \
    transformers==4.57.3 \
    tokenizers==0.22.2 \
    huggingface-hub==0.36.0 \
    safetensors==0.7.0 \
    hf-xet==1.2.0
echo "  ✓ HuggingFace stack installed"

# ── 6. fair-esm (Facebook ESM — required by ESMFold) ─────────────────────────
echo ""
echo "▸ Installing fair-esm from GitHub (Facebook's ESM repo)..."
pip install -q \
    "fair-esm @ git+https://github.com/facebookresearch/esm.git@2b369911bb5b4b0dda914521b9475cad1656b2ac"
echo "  ✓ fair-esm installed"

# ── 7. torch-geometric ────────────────────────────────────────────────────────
echo ""
echo "▸ Installing torch-geometric..."
pip install -q torch-geometric==2.7.0
echo "  ✓ torch-geometric installed"

# ── 8. Bioinformatics packages ────────────────────────────────────────────────
echo ""
echo "▸ Installing bioinformatics packages..."
pip install -q \
    biotite==1.5.0 \
    biotraj==1.2.2 \
    pydssp==0.9.1
echo "  ✓ Bio packages installed"

# ── 9. JAX (CUDA 12 build — compatible with CUDA 13 drivers) ─────────────────
#    JAX does not yet have CUDA 13 wheels. The CUDA 12 build works fine.
echo ""
echo "▸ Installing JAX with CUDA 12 support..."
pip install -q \
    "jax[cuda12]==0.9.0" \
    jaxlib==0.9.0 \
    chex==0.1.91 \
    optax==0.2.6 \
    opt_einsum==3.4.0 \
    dm-tree==0.1.9 \
    ml_dtypes==0.5.4
echo "  ✓ JAX installed"

# ── 10. Remaining utility packages ────────────────────────────────────────────
echo ""
echo "▸ Installing utility packages..."
pip install -q \
    click==8.3.1 \
    regex==2025.11.3 \
    sympy==1.14.0 \
    networkx==3.6.1 \
    filelock==3.20.2 \
    fsspec==2025.12.0 \
    xxhash==3.6.0 \
    wrapt==2.0.1 \
    toolz==1.1.0 \
    msgpack==1.1.2 \
    svgwrite==1.4.3 \
    absl-py==2.4.0 \
    aiohttp==3.13.3 \
    multidict==6.7.0 \
    yarl==1.22.0
echo "  ✓ Utilities installed"

# ── 11. Flask (for the ESMFold server) ───────────────────────────────────────
echo ""
echo "▸ Installing Flask server dependencies..."
pip install -q flask flask-cors
echo "  ✓ Flask installed"

# ── 12. PyRosetta ─────────────────────────────────────────────────────────────
echo ""
echo "▸ Looking for PyRosetta wheel..."
ROSETTA_WHL=$(ls pyrosetta-*.whl 2>/dev/null | head -n 1)
if [ -n "$ROSETTA_WHL" ]; then
    echo "  Found: $ROSETTA_WHL"
    pip install -q "$ROSETTA_WHL"
    echo "  ✓ PyRosetta installed"
else
    echo "  ⚠ No PyRosetta .whl file found in this directory."
    echo "    Download from: https://graylab.jhu.edu/download/PyRosetta4/archive/wheels/"
    echo "    Then run:  pip install pyrosetta-*.whl"
    echo "    (The server will still work without it if you don't use PyRosetta features.)"
fi

# ── 13. Done ──────────────────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════"
echo "  ✓ Environment setup complete!"
echo "═══════════════════════════════════════════"
echo ""
echo "  To activate this environment in the future:"
echo "    source $VENV_DIR/bin/activate"
echo ""
echo "  To start the ESMFold server:"
echo "    source $VENV_DIR/bin/activate"
echo "    python esmfold_server.py"
echo ""
echo "  If you run into GPU memory issues, try:"
echo "    export PYTORCH_ALLOC_CONF=expandable_segments:True"
echo "    python esmfold_server.py"
echo ""

# ── Quick sanity check ────────────────────────────────────────────────────────
echo "▸ Running quick sanity check..."
python - <<'EOF'
import torch
print(f"  PyTorch version : {torch.__version__}")
print(f"  CUDA available  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA device     : {torch.cuda.get_device_name(0)}")
    print(f"  CUDA version    : {torch.version.cuda}")
try:
    import transformers
    print(f"  Transformers    : {transformers.__version__}")
except ImportError:
    print("  Transformers    : NOT FOUND")
try:
    import esm
    print(f"  fair-esm        : ✓")
except ImportError:
    print("  fair-esm        : NOT FOUND")
try:
    import flask
    print(f"  Flask           : {flask.__version__}")
except ImportError:
    print("  Flask           : NOT FOUND")
EOF

echo ""
echo "  If all looks good above, you're ready to go!"
echo ""