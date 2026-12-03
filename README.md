> Code referenced from: Gammill, C., and Tamil, L. ”De novo Protein Generating Model via Structure-Aware
Graph Neural Networks.” bioRxiv, November 2026.
Gammill, C., and Tamil, L. ”Iterative Refinement for Structural Optimization of De
Novo Protein Sequences.” bioRxiv, November 2026.
Gammill, C., and Tamil, L. ”An Interactive Bidirectional De Novo Protein Design
System.” bioRxiv, November 2026.

## How to Use

1. Run `Data_Prep/fetch_databases.sh`

   Run this in terminal, not VS Code as VS Code will for some reason cause memory issues.
   This should produce a folder called `Public_databases` — if it is not in your main folder, move it there.

2. Create a virtual environment with `requirements.txt`
```
   python -m venv yourVenv
   source yourVenv/bin/activate
   pip install -r requirements.txt
```

   There may be deprecation issues with ESMFold — if that happens, best of luck.

3. Run `Data_Prep/extract_mmcif.py`
```
   python3 Data_Prep/extract_mmcif.py
```

   If you run into issues, it will likely be here. This should produce files called
   `extracted_proteins_chunk_0000X.json` in the `extracted_chunks/` folder. There is an
   example of what failed loads look like in that folder — the code is built to ignore them,
   so don't worry. Move any desired evaluation data to the `evaluation_chunks/` folder.

4. Run training
```
   python3 -m Train_Code.runTrain
```

   If you run into memory issues:
```
   export PYTORCH_ALLOC_CONF=expandable_segments:True
   python3 -m Train_Code.runTrain
```

   Training will start from the pretrained model and save checkpoints to `New_Models/`.

5. Run evaluation
```
   python3 -m Evaluation_Code.runEvaluateRepeat
```

   This file is also where you can configure loss weights and number of passes.

6. Generate graphs
```
   python3 -m Evaluation_Code.graphGeneration
```

   There are other graph scripts in the folder, but they require a separate program to work
   with the ProteinMPNN model — they are kept in case anyone wants to compare the models.

7. Complain and ping me about my bad code

   If anything becomes deprecated, let me know and I will see what I can do.

8. Try your own things

   I personally don't think this model is at its limit.

9. For running the server

   You will need a separate Venv, requirement.txt is in the protein_creation_code. cd the protein_creation_code directory, go into the Venv, and use it with python esmfold_server.py, (you can change
   out the model that is used), then you will split terminal in VS code or open a second terminal go back into the directory and Venv, then run xdg-open protein_viewer.html
   
