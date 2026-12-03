from transformers import EsmTokenizer
tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")

amino_acids = [
    ("ALA","A"), ("CYS","C"), ("ASP","D"), ("GLU","E"), ("PHE","F"),
    ("GLY","G"), ("HIS","H"), ("ILE","I"), ("LYS","K"), ("LEU","L"),
    ("MET","M"), ("ASN","N"), ("PRO","P"), ("GLN","Q"), ("ARG","R"),
    ("SER","S"), ("THR","T"), ("VAL","V"), ("TRP","W"), ("TYR","Y"),
    ("UNK","X"),
]
for three, one in amino_acids:
    token_id = tokenizer.convert_tokens_to_ids(one)
    print(f"{three} ({one}) → {token_id}")