import torch
from torch.utils.data import DataLoader
from torch import nn
from torch.optim import AdamW
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from typing import Iterable, Sequence, Optional, Literal
import os
from pathlib import Path
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    classification_report,
)


from .dataset import TextDataset
from .cefg.cefg import CEFG
from .CustomLogger import CustomLogger

class TrainingPipeline:

    learning_rate: float
    metrics_histories: dict[str, dict[str, list[float]]] # e.g. {"metric": {"train": [...], "test": [...]}}
    checkpoints_dir: str
    name: str
    best_f1: float

    train_dataset: TextDataset
    test_dataset: TextDataset
    model: CEFG
    loss_fn: nn.Module
    optimizer: torch.optim.Optimizer
    device: torch.device
    logger: CustomLogger
    
    def __init__(self, 
                 train_dataset: TextDataset,
                 test_dataset: TextDataset,
                 val_dataset: TextDataset,
                 model: CEFG,
                 learning_rate: float,
                 name: str = "Training Pipeline",
                 show_logs: bool = True,
                 checkpoints_dir: str = "checkpoints/"
                 ):
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.val_dataset = val_dataset
        self.checkpoints_dir = checkpoints_dir
        self.name = name
        self.model = model
        self.learning_rate = learning_rate
        self.best_f1 = 0.0

        self.loss_fn = nn.BCEWithLogitsLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = CustomLogger(name=name, show_logs=show_logs).get_logger()

        # Init metrics histories
        self.metrics_histories = {}
        self.initialize_metrics([
            "loss",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "balanced_accuracy",
            "matthews_corrcoef",
            "cohen_kappa",
            "No-Entity Prediction Rate (NEPR)",
            "No-Hyperedge Prediction Rate (NHPR)"
        ])

    def clear_metrics(self):
        self.metrics_histories = {}
        self.initialize_metrics([
            "loss",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "balanced_accuracy",
            "matthews_corrcoef",
            "cohen_kappa"
        ])
        self.best_f1 = 0.0
    
    def initialize_metrics(self, metric_names: Iterable[str]):
        for metric in metric_names:
            self.metrics_histories[metric] = {"train": [], "test": [], "val": []}

    def register_epoch_metric(self, 
                              phase: Literal["train", "test", "val"], 
                              all_labels: Sequence[int], 
                              all_preds: Sequence[int], 
                              loss: float,
                              NEPR: float,
                              NHPR: float,
                              epoch: Optional[int] = None
                              ):
        
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        bal_acc = balanced_accuracy_score(all_labels, all_preds)
        mcc = matthews_corrcoef(all_labels, all_preds)
        cohen_kap = cohen_kappa_score(all_labels, all_preds)

        self.metrics_histories["loss"][phase].append(loss)
        self.metrics_histories["accuracy"][phase].append(acc)
        self.metrics_histories["precision"][phase].append(prec)
        self.metrics_histories["recall"][phase].append(rec)
        self.metrics_histories["f1_score"][phase].append(f1)
        self.metrics_histories["balanced_accuracy"][phase].append(bal_acc)
        self.metrics_histories["matthews_corrcoef"][phase].append(mcc)
        self.metrics_histories["cohen_kappa"][phase].append(cohen_kap)
        self.metrics_histories["No-Entity Prediction Rate (NEPR)"][phase].append(NEPR)
        self.metrics_histories["No-Hyperedge Prediction Rate (NHPR)"][phase].append(NHPR)
        
        epoch = epoch if epoch is not None else len(self.metrics_histories["loss"][phase])

        conf_matrix = confusion_matrix(all_labels, all_preds, labels=[0, 1])
        self.logger.info(f"Confusion matrix (rows=true, cols=pred) in {phase} phase:")
        print("\t\tpred Critical\tpred Conspiracy")
        print(f"true Critical\t{conf_matrix[0,0]:>14d}\t{conf_matrix[0,1]:>16d}")
        print(f"true Conspiracy\t{conf_matrix[1,0]:>14d}\t{conf_matrix[1,1]:>16d}")

        report = classification_report(all_labels, all_preds, labels=[0, 1],target_names=["Critical", "Conspiracy"], zero_division=0)
        self.logger.info(f"\nClassification report in {phase} phase:")
        print(report)

        if epoch != -1 : filepath = os.path.join(self.checkpoints_dir, self.name, f"checkpoint_{epoch}", "metrics", phase)
        else: filepath = os.path.join(self.checkpoints_dir, self.name, "best", "metrics")
        os.makedirs(filepath, exist_ok=True)
        # Save the metrics
        self.save_confussion_matrix_plot(phase, all_labels, all_preds, epoch-1, filepath)
        
        with open(os.path.join(filepath, "metrics.json"), "w") as f:
            json.dump({
                "loss": loss,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "balanced_accuracy": bal_acc,
                "matthews_corrcoef": mcc,
                "cohen_kappa": cohen_kap,
                "No-Entity Prediction Rate (NEPR)": NEPR,
                "No-Hyperedge Prediction Rate (NHPR)": NHPR
            }, f, indent=4)

        with open(os.path.join(filepath, "classification_report.txt"), "w") as f:
            f.write(report)

    def save_confussion_matrix_plot(
        self, 
        phase: Literal["test", "val"], 
        all_labels: Sequence[int], 
        all_preds: Sequence[int], 
        epoch: int,
        save_folder: str
    ):
        conf_matrix = confusion_matrix(all_labels, all_preds, labels=[0, 1])

        fig, ax = plt.subplots(figsize=(6, 5))
        cax = ax.matshow(conf_matrix, cmap=plt.cm.Blues)

        plt.title(f'Confusion Matrix - {phase.capitalize()} Phase - Epoch {epoch+1}')
        fig.colorbar(cax)

        # Set ticks BEFORE labels
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Critical', 'Conspiracy'])
        ax.set_yticklabels(['Critical', 'Conspiracy'])

        for i in range(2):
            for j in range(2):
                ax.text(j, i, conf_matrix[i, j], va='center', ha='center', color='black')

        plt.xlabel('Predicted')
        plt.ylabel('True')

        #filepath = os.path.join(self.checkpoints_dir, self.name, f"checkpoint_{epoch}", "metrics", phase)
        os.makedirs(save_folder, exist_ok=True)
        plt.savefig(os.path.join(save_folder, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    def train(self, epochs: int = 10):
        save_path = os.path.join(self.checkpoints_dir, self.name)
        os.makedirs(save_path, exist_ok=True)

        train_dataloader = DataLoader(self.train_dataset, batch_size=self.train_dataset.batch_size, shuffle=True)
        test_dataloader = DataLoader(self.test_dataset, batch_size=self.test_dataset.batch_size, shuffle=False)
        #val_dataloader = DataLoader(self.val_dataset, batch_size=self.val_dataset.batch_size, shuffle=False)

        self.model.train()
        current_tau = self.model.get_current_gumbel_tau()
        decrease = (current_tau - 1e-6) / epochs  # Decrease to a minimum of 1e-6 over all epochs

        for epoch in range(epochs):
            time_start = time.time()
            
            self.train_epoch(train_dataloader, epoch)
            self.evaluate(test_dataloader, epoch, phase="test")
            #self.evaluate(val_dataloader, epoch, phase="val")

            # Update Gumbel temperature
            current_tau = max(1e-6, current_tau - decrease)
            self.model.update_gumbel_tau(current_tau)

            time_end = time.time()
            epoch_time = time_end - time_start
            self.logger.info(f"Epoch {epoch+1}/{epochs} completed in {epoch_time:.2f} seconds.")

            self.save_check_point(epoch+1)

            # Early stopping condition
            if self.metrics_histories["f1_score"]["test"][-1] == 1.0:
                self.logger.info("Early stopping: F1-score reached 1.0 on test set.")
                break
            elif self.metrics_histories["No-Entity Prediction Rate (NEPR)"]["test"][-1] > 0.35:
                self.logger.info("Early stopping: NEPR above 35% on test set.")
                break
            elif self.metrics_histories["No-Hyperedge Prediction Rate (NHPR)"]["test"][-1] > 0.35:
                self.logger.info("Early stopping: NHPR above 35% on test set.")
                break
            elif self.metrics_histories["f1_score"]["test"][-1] < 0.55:
                self.logger.info("Early stopping: F1-score below 0.55 on test set.")
                break

        # Save the plots of the metrics histories and clean it
        for metric, histories in self.metrics_histories.items():
            self.plot_histories(
                list_hist=[histories["train"], histories["test"], histories["val"]],
                labels=["Train", "Test", "Validation"],
                title=f"{metric.capitalize()} over Epochs",
                xlabel="Epoch",
                ylabel=metric.capitalize(),
                filename=f"{save_path}/{metric}_history.png",
                show=False
            )
        # save also the metrics dict in JSON
        with open(f"{save_path}/metrics_histories.json", "w") as f:
            json.dump(self.metrics_histories, f, indent=4)

        # Final evaluation with the best model
        self.logger.info("Loading best model for final evaluation...")
        best_model_path = os.path.join(self.checkpoints_dir, self.name,"best", "best_model.pt")
        self.model.load(best_model_path)
        self.evaluate(test_dataloader, epoch=-1, phase="test")
        #self.evaluate(val_dataloader, epoch=-1, phase="val")
        ret = self.best_f1
        self.clear_metrics()
        return ret

    def plot_histories(
        self,
        list_hist: Sequence[Sequence[float]],
        labels: Sequence[str],
        title: str,
        xlabel: str,
        ylabel: str,
        filename: str,
        show: bool = False,
    ):
        """
        Plot one or more histories over epochs.

        Each history is assumed to be a sequence of values per epoch:
            hist[0] -> epoch 1, hist[1] -> epoch 2, ...

        Parameters
        ----------
        list_hist : Sequence[Sequence[float]]
            List of histories (e.g. loss/metric per epoch).
        labels : Sequence[str]
            Labels for each history; same length as `list_hist`.
        title : str
            Plot title.
        xlabel : str
            X-axis label (e.g. "Epoch").
        ylabel : str
            Y-axis label (e.g. "Loss").
        filename : str
            Path where the plot will be saved.
        show : bool, default False
            If True, display the figure with plt.show().
        """
        if not list_hist:
            raise ValueError("list_hist is empty, nothing to plot.")

        if len(list_hist) != len(labels):
            raise ValueError(
                f"len(list_hist)={len(list_hist)} and len(labels)={len(labels)} must match."
            )

        fig, ax = plt.subplots(figsize=(8, 6))

        for hist, label in zip(list_hist, labels):
            if not hist:
                self.logger.warning(f"Warning: empty history for label '{label}', skipping.")
                continue

            # epochs 1..N
            epochs = range(1, len(hist) + 1)
            ax.plot(epochs, hist, label=label)

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        path = Path(filename)
        if path.parent and not path.parent.exists(): path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(path, dpi=300, bbox_inches="tight")
        self.logger.info(f"Plot saved as '{path}'")

        if show: plt.show()

        plt.close(fig)

    def evaluate(self, dataloader, epoch, phase: Literal["test", "val"]):
        self.model.eval()
        eval_loss = 0.0
        all_preds = []
        all_labels = []
        
        self.model.eval()

        acumulated_NEP = 0
        acumulated_NHP = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Evaluating Epoch {epoch+1}", unit="batch"):
                text, is_conspiracy = batch
                is_conspiracy = is_conspiracy.to(self.device).float()

                ret = self.model(text)
                y, entities_info, batched_hypergraphs, batched_convoluted_graph, no_entity_found_register, no_hyperedge_found_register, hyperlink_logits, pre_enricher_hypergraphs = ret
                y = y.squeeze(-1)

                acumulated_NEP += sum(no_entity_found_register)
                acumulated_NHP += sum(no_hyperedge_found_register)
    
                loss = self.loss_fn(y, is_conspiracy)
                eval_loss += loss.item()

                # Convert logits to binary predictions
                preds = (torch.sigmoid(y) > 0.5).int().cpu().numpy()
                labels = is_conspiracy.cpu().numpy().astype(int)
                
                all_preds.extend(preds)
                all_labels.extend(labels)
                
                del text, y
                torch.cuda.empty_cache()
        
        self.register_epoch_metric(
            phase=phase,
            all_labels=all_labels,
            all_preds=all_preds,
            loss=eval_loss / len(dataloader),
            NEPR=acumulated_NEP / len(self.test_dataset if phase=="test" else self.test_dataset),
            NHPR=acumulated_NHP / len(self.test_dataset if phase=="test" else self.test_dataset),
            epoch=epoch
        )

    def train_epoch(self, train_dataloader, epoch):
        train_loss = 0.0
        self.model.train()
        all_preds = []
        all_labels = []

        acumulated_NEP = 0
        acumulated_NHP = 0

        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch+1}", unit="batch"):
            text, is_conspiracy = batch
            is_conspiracy = is_conspiracy.to(self.device).float()
            
            ret = self.model(text)
            y, entities_info, batched_hypergraphs, batched_convoluted_graph, no_entity_found_register, no_hyperedge_found_register, hyperlink_logits, pre_enricher_hypergraphs = ret
            y = y.squeeze(-1)
            
            acumulated_NEP += sum(no_entity_found_register)
            acumulated_NHP += sum(no_hyperedge_found_register)

            loss = self.loss_fn(y, is_conspiracy)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()

            preds = (torch.sigmoid(y) > 0.5).int().cpu().numpy()
            labels = is_conspiracy.cpu().numpy().astype(int)
                
            all_preds.extend(preds)
            all_labels.extend(labels)
            
            del text, y
            torch.cuda.empty_cache()

        self.register_epoch_metric(
            phase="train",
            all_labels=all_labels,
            all_preds=all_preds,
            loss=train_loss / len(train_dataloader),
            NEPR=acumulated_NEP / len(self.train_dataset),
            NHPR=acumulated_NHP / len(self.train_dataset)
        )
    
    def save_check_point(self, epoch):
        self.logger.info(f"Saving checkpoint for epoch {epoch}...")

        check_point_path = os.path.join(self.checkpoints_dir, self.name, f"checkpoint_{epoch}")
        os.makedirs(check_point_path, exist_ok=True)
        self.model.save(os.path.join(check_point_path, "model.pt"))

        f1_score = self.metrics_histories["f1_score"]["test"][-1]

        if epoch == 1: # if is the first epoch, save as the best model
            self.best_f1 = f1_score
            best_model_path = os.path.join(self.checkpoints_dir, self.name,"best", "best_model.pt")
            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
            self.model.save(best_model_path)
            self.logger.info(f"Initial best model saved with F1-score: {self.best_f1:.4f}")

        if f1_score > self.best_f1:
            self.best_f1 = f1_score
            best_model_path = os.path.join(self.checkpoints_dir, self.name,"best", "best_model.pt")
            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
            self.model.save(best_model_path)
            self.logger.info(f"New best model saved with F1-score: {self.best_f1:.4f}")