import argparse
import os
import warnings
from time import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataloader_sql import DTIDataset
from models import HitScreen
from trainer import Trainer
from utils import set_seed, graph_collate_func, mkdir
from lora_utils import configure_lora_head, trainable_summary


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "1"):
        return True
    if value in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="HitScreen for DTI prediction")
    
    # Data parameters
    parser.add_argument('--data', 
                        default="/share/home/u25511/wangyan/HitScreen/data/finetune_DEL_samples_filtered/AuroraA", 
                        type=str, help='dataset path')
    parser.add_argument('--result_output_dir', default="./result", type=str, 
                       help="Output directory for results")
    parser.add_argument('--run_name', default=None, type=str,
                       help="Optional name appended to the output directory for experiment tracking")
    parser.add_argument('--result_save_model', default=True, type=str2bool, 
                       help="Whether to save the model")
    
    # Model architecture parameters
    add_model_args(parser)
    
    # Training parameters
    parser.add_argument('--max_epoch', default=10, type=int, help="Maximum number of epochs")
    parser.add_argument('--batch_size', default=32, type=int, help="Batch size")
    parser.add_argument('--num_workers', default=7, type=int, help="Number of workers")
    parser.add_argument('--lr', default=5e-5, type=float, help="Learning rate")
    parser.add_argument('--weight_decay', default=1e-4, type=float, help="Weight decay (L2 penalty)") # 🌟 新增这一行
    parser.add_argument('--seed', default=2048, type=int, help="Random seed")
    parser.add_argument('--run_device', default='cuda:0', type=str, 
                        help="compute device (e.g., 'cpu', 'cuda:0')")
    parser.add_argument('--pos_neg_ratio', default=0.5, type=float,
                        help="Positive:Negative sample ratio. e.g., 1.0=1:1, 0.5=1:2, 0.1=1:10. -1=use all data") #改采样
    parser.add_argument('--checkpoint_path',
                        default='/share/home/u25511/wangyan/HitScreen/results/data_v4_without_CHEMBL_DUDE_targets_and_homologs/best_model_epoch_16.pth',
                        type=str, help="Path to the pretrained checkpoint used for fine-tuning")
    parser.add_argument('--finetune_strategy', choices=['precise_qv', 'lora_head'],
                        default='precise_qv')
    parser.add_argument('--lora_rank', default=4, type=int)
    parser.add_argument('--lora_alpha', default=8.0, type=float)
    parser.add_argument('--lora_dropout', default=0.05, type=float)
    
    return parser.parse_args()


def add_model_args(parser):
    """Add model architecture arguments."""
    # CoAttention parameters/协同注意力参数
    parser.add_argument('--layer', default=1, type=int, help="Number of layers")
    parser.add_argument('--hidden_size', default=128, type=int, help="Hidden size")
    parser.add_argument('--multi_head', default=8, type=int, help="Number of multi heads")
    parser.add_argument('--dropout', default=0.5, type=float, help="Dropout rate")

    # Drug feature extractor/药物特征提取
    parser.add_argument('--is_LigandGCN', type=str2bool, default=True, 
                       help="Whether to use GCN for extracting ligand features")
    parser.add_argument('--is_unimol_Ligand', type=str2bool, default=True, 
                       help="Whether to use unimol for extracting ligand features")
    parser.add_argument('--ligand_node_in_feats', default=75, type=int, 
                       help="Number of input features for ligand nodes")
    parser.add_argument('--ligand_padding', default=True, type=bool, 
                       help="Whether to pad ligand features")
    parser.add_argument('--ligand_hidden_layers', default=[128, 128, 128], type=list, 
                       help="Hidden layers for ligand feature extractor")
    parser.add_argument('--gcn_ligand_node_in_embedding', default=128, type=int, 
                       help="Input embedding size for ligand nodes")
    parser.add_argument('--unimol_ligand_node_in_embedding', default=512, type=int, 
                       help="Input embedding size for ligand nodes")
    parser.add_argument('--ligand_max_nodes', default=300, type=int, 
                       help="Maximum number of nodes for ligands")
    parser.add_argument('--smiles_db_path', 
                       default='/share/home/u25511/wangyan/HitScreen/data/finetune_DEL_samples_filtered/finetune_DEL_AuroraA_molecule_embeddings.db', 
                       type=str, help="Path to SQLite database with SMILES embeddings")
    parser.add_argument('--drug_embedding_dim', default=512, type=int,
                       help="Dimension of drug embeddings")

    # Protein feature extractor/蛋白特征提取
    parser.add_argument('--is_ProteinCNN', type=str2bool, default=False, 
                       help="Whether to use CNN for extracting protein features")
    parser.add_argument('--is_esm_Protein', type=str2bool, default=True, 
                       help="Whether to use ESM for extracting protein features")
    parser.add_argument('--protein_num_filters', default=[128, 128, 128], type=list, 
                       help="Number of filters for protein feature extractor")
    parser.add_argument('--protein_kernel_size', default=[3, 6, 9], type=list, 
                       help="Kernel sizes for protein feature extractor")
    parser.add_argument('--protein_embedding_dim', default=128, type=int, 
                       help="Embedding dimension for protein features")
    parser.add_argument('--protein_language_model_embedding_dim', default=1536, type=int, 
                       help="Embedding dimension for protein language models: Ankh = 1536, ProtT5 = 1024, ESM-2 150M = 640")
    parser.add_argument('--protein_padding', default=True, type=bool, 
                       help="Whether to pad protein features")
    parser.add_argument('--protein_db_path', 
                       default='/share/home/u25511/wangyan/HitScreen/data/finetune_DEL_samples_filtered/lml_Ankh_Large_protein_embeddings.db', 
                       type=str, help="Path to SQLite database with protein embeddings")
    parser.add_argument('--protein_padding_length', default=1200, type=int,
                       help="Length to pad protein sequences to")

    # MLP decoder/MLP解码器
    parser.add_argument('--decoder_name', default="MLP", type=str, help="Decoder name")
    parser.add_argument('--decoder_in_dim', default=256, type=int, help="Input dimension for decoder")
    parser.add_argument('--decoder_hidden_dim', default=128, type=int, help="Hidden dimension for decoder")
    parser.add_argument('--decoder_out_dim', default=64, type=int, help="Output dimension for decoder")
    parser.add_argument('--decoder_binary', default=1, type=int, help="Binary setting for decoder")

def setup_device(device_str):
    """Set up the computing device."""
    if torch.cuda.is_available() and 'cuda' in device_str:
        return torch.device(device_str)
    return torch.device('cpu')


def load_datasets(data_path, args):
    """
    Load training and validation datasets.
    
    Parameters:
    -----------
    data_path : str
        Path to the directory containing train.csv and val.csv
    args : argparse.Namespace
        Command line arguments
        
    Returns:
    --------
    tuple
        (train_dataset, val_dataset)
    """
    train_path = os.path.join(data_path, 'train.csv')
    val_path = os.path.join(data_path, "val.csv")
    
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    train_pos = int((df_train["Y"] == 1).sum())
    train_neg = int((df_train["Y"] == 0).sum())
    val_pos = int((df_val["Y"] == 1).sum())
    val_neg = int((df_val["Y"] == 0).sum())
    if args.pos_neg_ratio > 0:
        sampled_neg = min(int(train_pos / args.pos_neg_ratio), train_neg)
        print(
            f"Training sampling: pos={train_pos}, neg_sampled={sampled_neg}, "
            f"pos:neg ~= 1:{sampled_neg / max(train_pos, 1):.2f}"
        )
    else:
        print(f"Training uses all data: pos={train_pos}, neg={train_neg}")
    print(f"Validation uses all data: pos={val_pos}, neg={val_neg}")
    
    train_dataset = DTIDataset(
        list_IDs=df_train.index.values,
        df=df_train,
        protein_language_model_embedding_dim=args.protein_language_model_embedding_dim,  
        smiles_db_path=args.smiles_db_path,
        protein_db_path=args.protein_db_path,
        is_LigandGCN=args.is_LigandGCN, 
        is_unimol_Ligand=args.is_unimol_Ligand, 
        is_ProteinCNN=args.is_ProteinCNN, 
        is_esm_Protein=args.is_esm_Protein,
        max_drug_nodes=args.ligand_max_nodes, 
        protein_padding_length=args.protein_padding_length, 
        drug_embedding_dim=args.drug_embedding_dim,
        pos_neg_ratio=args.pos_neg_ratio
    )

    val_dataset = DTIDataset(
        list_IDs=df_val.index.values,
        df=df_val,
        protein_language_model_embedding_dim=args.protein_language_model_embedding_dim,  
        smiles_db_path=args.smiles_db_path,                      
        protein_db_path=args.protein_db_path,                                           
        is_LigandGCN=args.is_LigandGCN, 
        is_unimol_Ligand=args.is_unimol_Ligand, 
        is_ProteinCNN=args.is_ProteinCNN, 
        is_esm_Protein=args.is_esm_Protein,
        max_drug_nodes=args.ligand_max_nodes, 
        protein_padding_length=args.protein_padding_length, 
        drug_embedding_dim=args.drug_embedding_dim,
        pos_neg_ratio=-1
)

    
    return train_dataset, val_dataset


def create_data_loaders(train_dataset, val_dataset, args):
    """Create data loaders for training and validation."""
    train_params = {
        'batch_size': args.batch_size, 
        'shuffle': True, 
        'num_workers': args.num_workers,
        'drop_last': True, 
        'collate_fn': graph_collate_func
    }
    
    val_params = {
        'batch_size': args.batch_size, 
        'shuffle': False, 
        'num_workers': args.num_workers,
        'drop_last': False, 
        'collate_fn': graph_collate_func
    }
    
    train_loader = DataLoader(train_dataset, **train_params)
    val_loader = DataLoader(val_dataset, **val_params)
    
    return train_loader, val_loader


def main():
    """Main function to run the model training."""
    # Parse arguments and set up environment/解析参数并设置环境
    args = parse_arguments()
    device = setup_device(args.run_device)
    torch.cuda.empty_cache()
    warnings.filterwarnings("ignore", message="invalid value encountered in divide")
    set_seed(args.seed)
    
    # Set up output directory/设置输出目录
    output_name = args.data.split("/")[-1]
    if args.run_name:
        output_name = f"{output_name}_{args.run_name}"
    args.result_output_dir = "./results/" + output_name
    mkdir(args.result_output_dir)
    
    # Print configuration information/打印配置信息
    print(f"Hyperparameters: {dict(vars(args))}")
    print(f"Running on: {device}", end="\n\n")
    
    # Load datasets and create data loaders/调用并构建好训练和验证的数据流。
    train_dataset, val_dataset = load_datasets(args.data, args)
    train_loader, val_loader = create_data_loaders(train_dataset, val_dataset, args)
    
    # Initialize model, optimizer, and trainer/初始化模型、优化器和训练器
    model = HitScreen(args).to(device)
    # print(model)
    # --- 临时添加下面这行 ---
    # for name, _ in model.named_parameters():
    #     print(f"发现参数层: {name}")
# -----------------------

    # # ================= 🚀 强行读档补丁开始 =================
    # # 注意：这里的 .pth 文件名一定要换成你 L40 最终跑出来、保存在 results 目录下的那个最新文件！
    checkpoint_path = args.checkpoint_path
    if os.path.exists(checkpoint_path):
        print(f"🔄 发现存档文件，正在强行注入历史记忆: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("✅ 记忆读取完毕！准备满血继续训练...")
    else:
        print("⚠️ 未找到存档文件，将从头开始训练。")
    # ================= 🚀 强行读档补丁结束 =================

    # total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print(f"Total number of parameters: {total_params}")
    
    # optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

#     # ================= ❄️ 冻结策略开始 =================
#     print("正在应用微调策略：冻结底层特征提取器，仅训练解码器...")
#     # 遍历模型的所有参数
#     for name, param in model.named_parameters():
#     # 🌟 关键修改：将 'decoder' 换成你打印出来的 'mlp_classifier'
#         if 'mlp_classifier' not in name: 
#             param.requires_grad = False # 冻结：GNN、BCN 等特征提取层
#         else:
#             param.requires_grad = True  # 放行：仅更新最后三层全连接层 (fc1, fc2, fc3)
#             print(f"  -> [需更新梯度的层]: {name}")
# # ================= ❄️ 冻结策略结束 =================
# ================= 🎯 伪 LoRA 策略：精准解冻 =================
    if args.finetune_strategy == 'lora_head':
        injected = configure_lora_head(
            model, args.lora_rank, args.lora_alpha, args.lora_dropout
        )
        print("LoRA + head strategy; injected:", injected)
    else:
        print("正在应用精准微调策略：仅开放分类器与注意力 Q/V 投射层...")
        for name, param in model.named_parameters():
            if 'mlp_classifier' in name or 'linear_q' in name or 'linear_v' in name:
                param.requires_grad = True
                print(f"  -> [需更新梯度的层]: {name}")
            else:
                param.requires_grad = False
# =========================================================
    # 统计一下微调实际训练的参数量（会比原来少非常多）
    total_params, trainable_params, trainable_fraction = trainable_summary(model)
    print(
        f"Parameters total={total_params}, trainable={trainable_params}, "
        f"fraction={trainable_fraction:.6f}"
    )
    
    # 💡 核心修改：只把 requires_grad=True 的参数传给优化器！否则 PyTorch 会报错
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.lr, 
        weight_decay=args.weight_decay  # 🌟 关键：让优化器吃进这个参数
    )
    torch.backends.cudnn.benchmark = True
    
    trainer = Trainer(model, optimizer, device, train_loader, val_loader, args, experiment=None)
    
    # Train the model
    result = trainer.train()
    
    # Save model architecture
    with open(os.path.join(args.result_output_dir, "model_architecture.txt"), "w") as wf:
        wf.write(str(model))
    
    print(f"Directory for saving result: {args.result_output_dir}")
    
    return result


if __name__ == '__main__':
    start_time = time()
    result = main()
    end_time = time()
    print(f"Total running time: {round(end_time - start_time, 2)}s")
