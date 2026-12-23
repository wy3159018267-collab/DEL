import torch
import torch.nn as nn
import copy
import os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from models import binary_cross_entropy, entropy_logits
from prettytable import PrettyTable
from tqdm import tqdm


class Trainer(object):
    def __init__(self, model, optim, device, train_dataloader, val_dataloader, args, experiment=None):
        self.model = model
        self.optim = optim
        self.device = device
        self.epochs = args.max_epoch
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        self.step = 0
        self.experiment = experiment

        self.best_model_state = None
        self.best_epoch = None
        self.best_auroc = 0

        self.train_loss_epoch = []
        self.train_model_loss_epoch = []
        self.train_da_loss_epoch = []
        self.val_loss_epoch, self.val_auroc_epoch = [], []
        self.test_metrics = {}
        self.config = args 
        self.output_dir = args.result_output_dir
        self.current_epoch = 0

        valid_metric_header = ["# Epoch", "AUROC", "AUPRC", "Val_loss"]
        test_metric_header = ["# Best Epoch", "AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "Accuracy",
                              "Threshold", "Test_loss"]

        train_metric_header = ["# Epoch", "Train_loss", "Train_AUROC", "Train_AUPRC"]

        self.val_table = PrettyTable(valid_metric_header)
        self.test_table = PrettyTable(test_metric_header)
        self.train_table = PrettyTable(train_metric_header)
        self.train_auroc_epoch = []
        self.train_auprc_epoch = []


    def train(self):
        float2str = lambda x: '%0.4f' % x
        
        # ================= 🌟 添加早停初始化 =================
        patience = 3  # 容忍度：连续 3 个 epoch 验证集 AUROC 没提升就停 (可自行修改)
        patience_counter = 0
        print(f"\n🚀 已开启自动早停保护机制 (Patience: {patience})...")
        # ====================================================

        for i in range(self.epochs):
            self.current_epoch += 1

            train_loss, train_auroc, train_auprc = self.train_epoch()
            train_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [train_loss, train_auroc, train_auprc]))
            if self.experiment:
                self.experiment.log_metric("train_epoch model loss", train_loss, epoch=self.current_epoch)
                self.experiment.log_metric("train_epoch auroc", train_auroc, epoch=self.current_epoch)
                self.experiment.log_metric("train_epoch auprc", train_auprc, epoch=self.current_epoch)

            self.train_table.add_row(train_lst)
            self.train_loss_epoch.append(train_loss)
            self.train_auroc_epoch.append(train_auroc)
            self.train_auprc_epoch.append(train_auprc)
            
            # 打印训练集指标
            print('Training at Epoch ' + str(self.current_epoch) + ' with train loss ' + str(train_loss) 
                  + " Train_AUROC " + str(train_auroc) + " Train_AUPRC " + str(train_auprc))
            
            auroc, auprc, val_loss = self.test(dataloader="val")
            if self.experiment:
                self.experiment.log_metric("valid_epoch model loss", val_loss, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch auroc", auroc, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch auprc", auprc, epoch=self.current_epoch)
            val_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [auroc, auprc, val_loss]))
            self.val_table.add_row(val_lst)
            self.val_loss_epoch.append(val_loss)
            self.val_auroc_epoch.append(auroc)
            
            # ================= 🌟 核心早停逻辑植入 =================
            if auroc >= self.best_auroc:
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.best_auroc = auroc
                self.best_epoch = self.current_epoch
                patience_counter = 0  # 🎉 破纪录了，耐心值清零！
                print('🌟 Validation at Epoch ' + str(self.current_epoch) + ' with validation loss ' + str(val_loss) + " AUROC "
                  + str(auroc) + " AUPRC " + str(auprc) + " (New Best!)")
            else:
                patience_counter += 1 # ⚠️ 没破纪录，耐心值 +1
                print('Validation at Epoch ' + str(self.current_epoch) + ' with validation loss ' + str(val_loss) + " AUROC "
                  + str(auroc) + " AUPRC " + str(auprc) + f" | ⚠️ Patience: {patience_counter}/{patience}")

            model_path = os.path.join(self.output_dir, f"model_epoch_{self.current_epoch-1}.pth")
            if os.path.exists(model_path):
                os.remove(model_path)
            torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"model_epoch_{self.current_epoch}.pth"))
            
            # 🛑 触发早停检查
            if patience_counter >= patience:
                print(f"\n⛔ 触发早停机制！连续 {patience} 个 Epoch 验证集 AUROC 未能超过 {self.best_auroc:.4f}。")
                print("🛑 停止训练，防止模型死记硬背 (过拟合)。")
                break # 直接打断 for 循环！
            # ====================================================
 
        # 因为跳出了循环，代码会自动走到这里，执行保存结果
        self.save_result()
        print(f"\n✅ 训练与保存流程结束。历史最佳 AUROC 产生于 Epoch {self.best_epoch}。")
        return self.test_metrics

    def save_result(self):
        torch.save(self.best_model_state,
                    os.path.join(self.output_dir, f"best_model_epoch_{self.best_epoch}.pth"))
        torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"model_epoch_{self.current_epoch}.pth"))
        # state = {
        #     "train_epoch_loss": self.train_loss_epoch,
        #     "val_epoch_loss": self.val_loss_epoch,
        #     "test_metrics": self.test_metrics,
        #     "config": self.config
        # }

        # torch.save(state, os.path.join(self.output_dir, f"result_metrics.pt"))

        # Convert the Namespace object to a dictionary
        config_dict = vars(self.config)

        # Prepare the string to write to the file
        config_str = "\n".join(f"{key}: {value}" for key, value in config_dict.items())

        # Specify the file path for the configuration
        config_file_path = os.path.join(self.output_dir, "config.txt")

        # Write the configuration to the file
        with open(config_file_path, 'w') as file:
            file.write(config_str)


        val_prettytable_file = os.path.join(self.output_dir, "valid_markdowntable.txt")
        train_prettytable_file = os.path.join(self.output_dir, "train_markdowntable.txt")
        with open(val_prettytable_file, 'w') as fp:
            fp.write(self.val_table.get_string())
        with open(train_prettytable_file, "w") as fp:
            fp.write(self.train_table.get_string())


    def train_epoch(self):
        self.model.train()
        loss_epoch = 0
        num_batches = len(self.train_dataloader)
        y_label, y_pred = [], []  # 收集训练集的预测结果
        for i, (v_d,v_d_atomic_embedding, v_p_cnn, v_p_esm, labels) in enumerate(tqdm(self.train_dataloader)):
            self.step += 1
            # v_d,v_d_atomic_embedding,v_p, v_p_esm, labels = v_d.to(self.device),v_d_atomic_embedding.to(self.device), v_p.to(self.device), v_p_esm.to(self.device), labels.float().to(self.device)
            v_d = v_d.to(self.device) if v_d is not None else None
            v_d_atomic_embedding = v_d_atomic_embedding.to(self.device) if v_d_atomic_embedding is not None else None
            v_p_cnn = v_p_cnn.to(self.device) if v_p_cnn is not None else None
            v_p_esm = v_p_esm.to(self.device) if v_p_esm is not None else None
            labels = labels.float().to(self.device) if labels is not None else None
            self.optim.zero_grad()
            f, score = self.model(v_d,v_d_atomic_embedding, v_p_cnn, v_p_esm)
            n, loss = binary_cross_entropy(score, labels)
            loss.backward()
            self.optim.step()
            loss_epoch += loss.item()
            # 收集标签和预测值用于计算 AUROC/AUPRC
            y_label = y_label + labels.detach().to("cpu").tolist()
            y_pred = y_pred + n.detach().to("cpu").tolist()
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss.item(), step=self.step)
        loss_epoch = loss_epoch / num_batches
        # 计算训练集的 AUROC 和 AUPRC
        train_auroc = roc_auc_score(y_label, y_pred)
        train_auprc = average_precision_score(y_label, y_pred)
        print('Training at Epoch ' + str(self.current_epoch) + ' with training loss ' + str(loss_epoch)
              + " AUROC " + str(train_auroc) + " AUPRC " + str(train_auprc))
        return loss_epoch, train_auroc, train_auprc
            
    def test(self, dataloader="val"):
        test_loss = 0
        y_label, y_pred = [], []
        if dataloader == "val":
            data_loader = self.val_dataloader
        else:
            raise ValueError(f"Error key value {dataloader}")
        num_batches = len(data_loader)
        with torch.no_grad():
            self.model.eval()
            for i, (v_d,v_d_atomic_embedding, v_p_cnn, v_p_esm, labels) in enumerate(tqdm(data_loader)):

                # v_d,v_d_atomic_embedding,v_d_cls_embedding, v_p, labels = v_d.to(self.device),v_d_atomic_embedding.to(self.device), v_d_cls_embedding.to(self.device), v_p.to(self.device), labels.float().to(self.device)

                v_d = v_d.to(self.device) if v_d is not None else None
                v_d_atomic_embedding = v_d_atomic_embedding.to(self.device) if v_d_atomic_embedding is not None else None
                v_p_cnn = v_p_cnn.to(self.device) if v_p_cnn is not None else None
                v_p_esm = v_p_esm.to(self.device) if v_p_esm is not None else None
                labels = labels.float().to(self.device) if labels is not None else None

                f, score = self.model(v_d,v_d_atomic_embedding, v_p_cnn, v_p_esm)

                n, loss = binary_cross_entropy(score, labels)

                test_loss += loss.item()
                y_label = y_label + labels.to("cpu").tolist()
                y_pred = y_pred + n.to("cpu").tolist()
        auroc = roc_auc_score(y_label, y_pred)
        auprc = average_precision_score(y_label, y_pred)
        test_loss = test_loss / num_batches

        return auroc, auprc, test_loss



