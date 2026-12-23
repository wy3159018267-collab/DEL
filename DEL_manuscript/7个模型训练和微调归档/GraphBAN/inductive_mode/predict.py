
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import argparse
import warnings
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, RobertaModel
import esm
from models import GraphBAN
from lora_utils import inject_graphban_lora
from utils import set_seed, graph_collate_func, mkdir
from dataloader import DTIDataset, MultiDataLoader, DTIDataset2
from configs import get_cfg_defaults
from domain_adaptator import Discriminator
from trainer_pred import Trainer

# Set up argument parser
parser = argparse.ArgumentParser(description="Load train, val, test datasets and additional parameters.")
parser.add_argument("--test_path", type=str, required=True, help="Path to the test dataset.")
parser.add_argument("--trained_model", type=str, required=True, help='path to the saved model.pth')
parser.add_argument("--use_lora", action="store_true")
parser.add_argument("--lora_rank", type=int, default=4)
parser.add_argument("--lora_alpha", type=float, default=8.0)
parser.add_argument("--lora_dropout", type=float, default=0.05)
parser.add_argument("--save_dir", type=str, required=True, help='path to save the csv of prediction probabilities')
parser.add_argument("--output_dir", type=str, default=None, help="Directory to save metric tables.")
parser.add_argument("--esm_model_path", type=str, default=None, help="Optional local ESM model .pt path to avoid downloading on compute nodes.")
parser.add_argument("--chemberta_path", type=str, default=None, help="Optional local ChemBERTa directory to avoid downloading on compute nodes.")
parser.add_argument("--binary", type=int, default=None, choices=[1, 2], help="Override DECODER.BINARY for checkpoints with a 1- or 2-unit output head.")
args = parser.parse_args()

# Read test dataset
df_test = pd.read_csv(args.test_path)
df_test['Protein'] = df_test['Protein'].apply(lambda x: x[:1022] if len(x) > 1022 else x)
print('shape of your dataset:', df_test.shape)

# Setup the device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load ESM model for protein embeddings
if args.esm_model_path:
    print("Loading local ESM model:", args.esm_model_path)
    esm_model, alphabet = esm.pretrained.load_model_and_alphabet_local(args.esm_model_path)
else:
    esm_model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
esm_model = esm_model.eval().to(device)
batch_converter = alphabet.get_batch_converter()

# Function to get protein features
def Get_Protein_Feature(p_list):
    data_tmp = [(f"protein{i}", p[:1022]) for i, p in enumerate(p_list)]
    dictionary = {}
    for i in range((len(data_tmp) + 4) // 5):  # Process in chunks of 5
        data_part = data_tmp[i * 5:(i + 1) * 5]
        _, _, batch_tokens = batch_converter(data_part)
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = esm_model(batch_tokens, repr_layers=[33], return_contacts=False)
        token_representations = results["representations"][33]
        for j, (_, seq) in enumerate(data_part):
            emb_rep = token_representations[j, 1:len(seq) + 1].mean(0).cpu().numpy()
            dictionary[seq] = emb_rep
    return pd.DataFrame(dictionary.items(), columns=['Protein', 'esm'])

# Merge ESM features
pro_list_test = df_test['Protein'].unique()
df_test = pd.merge(df_test, Get_Protein_Feature(list(pro_list_test)), on='Protein', how='left')

# Load a pretrained ChemBERTa model and tokenizer for SMILES embeddings
model_name = args.chemberta_path or "DeepChem/ChemBERTa-77M-MTR"
print("Loading ChemBERTa model:", model_name)
model_chem = RobertaModel.from_pretrained(model_name, num_labels=2, add_pooling_layer=True).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Function to get ChemBERTa embeddings
def get_embeddings(df):
    emb_list = []
    for index, row in tqdm(df.iterrows(), total=df.shape[0], leave=False):
        encodings = tokenizer(row['SMILES'], return_tensors='pt', padding="max_length", max_length=290, truncation=True).to(device)
        with torch.no_grad():
            output = model_chem(**encodings)
            smiles_embeddings = output.last_hidden_state[0, 0].cpu().numpy()
            emb_list.append(smiles_embeddings)
    return emb_list

# Merge SMILES features and remove duplicate rows
df_test_unique = df_test.drop_duplicates(subset='SMILES')
emb_list_test = get_embeddings(df_test_unique)
df_test_unique['fcfp'] = emb_list_test
df_test = pd.merge(df_test, df_test_unique[['SMILES', 'fcfp']], on='SMILES', how='left')

# Configurations and model setup
cfg = get_cfg_defaults()
cfg.merge_from_file("inductive_mode/GraphBAN_DA.yaml")
cfg.defrost()
if args.output_dir is not None:
    cfg.RESULT.OUTPUT_DIR = args.output_dir
if args.binary is not None:
    cfg.DECODER.BINARY = args.binary
mkdir(cfg.RESULT.OUTPUT_DIR)
cfg.freeze()

# Set up the DataLoader
test_dataset = DTIDataset(df_test.index.values, df_test)
test_generator = DataLoader(test_dataset, batch_size=cfg.SOLVER.BATCH_SIZE, shuffle=False, num_workers=cfg.SOLVER.NUM_WORKERS, drop_last=False, collate_fn=graph_collate_func)

# Load GraphBAN model and optimizer
modelG = GraphBAN(**cfg).to(device)
opt = torch.optim.Adam(modelG.parameters(), lr=cfg.SOLVER.LR)

# Load trained model and train
if args.use_lora:
    injected = inject_graphban_lora(
        modelG, args.lora_rank, args.lora_alpha, args.lora_dropout
    )
    print("Injected LoRA modules:", injected)
modelG.load_state_dict(torch.load(args.trained_model, map_location=device))
trainer = Trainer(modelG, opt, device, test_generator, **cfg)
result, cm1, pred = trainer.train()

# Save results
df_test['pred'] = pred
save_path = args.save_dir
if not os.path.isabs(save_path):
    save_path = os.path.join(cfg.RESULT.OUTPUT_DIR, save_path)
os.makedirs(os.path.dirname(save_path), exist_ok=True)
df_test.to_csv(save_path, index=False)

print("\nThe prediction probabilities saved in " + save_path + '\n')
print("The prediction scores saved in " + os.path.join(cfg.RESULT.OUTPUT_DIR, "test_markdowntable_of_prediction_with_trained_model.txt"))
