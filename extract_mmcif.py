import os
import json
import gc
from Bio.PDB.MMCIFParser import MMCIFParser

public_db_path = "public_databases/mmcif_files"   # Your folder path
output_dir = "extracted_chunks"                   # Where to write chunked JSONs
chunk_size = 20000                                # Files per chunk
allowed_atoms = {"N", "CA", "C"}

os.makedirs(output_dir, exist_ok=True)
parser = MMCIFParser(QUIET=True)

# 1) Gather and sort all eligible files
all_files = []
for root, _, files in os.walk(public_db_path):
    for filename in files:
        if filename.lower().endswith((".cif", ".mmcif")):
            all_files.append(os.path.join(root, filename))
all_files.sort()  # deterministic order

total_files = len(all_files)
print(f"Found {total_files} files to process.")

# 2) Process in chunks
for start in range(100000, total_files, chunk_size):
    end = min(start + chunk_size, total_files)
    chunk_idx = start // chunk_size + 1  # 1-based index
    chunk_files = all_files[start:end]
    out_path = os.path.join(output_dir, f"extracted_proteins_chunk_{chunk_idx:05d}.json")

    # Skip if already done (lets you resume)
    if os.path.exists(out_path):
        print(f"Skipping chunk {chunk_idx} ({len(chunk_files)} files) — already exists: {out_path}")
        continue

    print(f"Processing chunk {chunk_idx}: files {start}–{end-1} ({len(chunk_files)} files)")
    data = {}
    processed_in_chunk = 0

    for i, filepath in enumerate(chunk_files, start=1):
        filename = os.path.basename(filepath)
        try:
            structure_id = os.path.splitext(filename)[0]
            structure = parser.get_structure(structure_id, filepath)
            data[structure_id] = {}

            for model in structure:
                for chain in model:
                    chain_id = chain.id
                    seq = []
                    coords = []

                    for residue in chain:
                        # Skip hetero/water
                        if residue.id[0] != " ":
                            continue

                        resname = residue.get_resname()
                        seq.append(resname)
                        residue_coords = {}

                        for atom in residue:
                            name = atom.get_name()
                            if name in allowed_atoms:
                                residue_coords[name] = atom.get_coord().tolist()

                        coords.append(residue_coords)

                    data[structure_id][chain_id] = {
                        "sequence": seq,
                        "coordinates": coords,
                    }

            processed_in_chunk += 1
            if i % 100 == 0:
                print(f"  Chunk {chunk_idx}: {i}/{len(chunk_files)} — last processed: {filename}")

        except Exception as e:
            print(f"  Failed to process {filename}: {e}")
        finally:
            # Free memory aggressively
            try:
                del structure
            except:
                pass

    # 3) Write chunk
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Wrote {out_path} | Processed {processed_in_chunk}/{len(chunk_files)} in chunk {chunk_idx}\n")

    # Free memory between chunks
    del data
    gc.collect()

print("All chunks complete.")
