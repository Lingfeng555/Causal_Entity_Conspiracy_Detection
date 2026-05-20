import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import json
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np

from src.models.Embedder import BertEmbedder
from src.dataset import TextDataset

def finetune_bert():
    # Hyperparameters
    BATCH_SIZE = 50
    LEARNING_RATE = 2e-5
    EPOCHS = 6
    WARMUP_STEPS = 0
    MAX_GRAD_NORM = 1.0
    SAVE_DIR = Path("models/test_bert")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Load datasets
    train_dataset = TextDataset(split="train", 
                                language="en", 
                                show_logs=True, 
                                with_annotations=False,
                                token_limit=None,
                                device="gpu", 
                                batch_size=BATCH_SIZE, 
                                n_process=4)
    test_dataset = TextDataset(split="test", 
                               language="en", 
                               show_logs=True, 
                               token_limit=None,
                               with_annotations=False,
                               device="gpu", 
                               batch_size=BATCH_SIZE, 
                               n_process=4)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize model
    embedder = BertEmbedder(
        checkpoint_path="models/finetuned_augmented_bert/best_model.pt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedder.to(device)

    # Add classification head if not present
    num_labels = 2  # Binary classification
    if not hasattr(embedder, 'classifier') or embedder.classifier.out_features != num_labels:
        embedder.classifier = nn.Linear(embedder.model.config.hidden_size, num_labels).to(device)

    # Optimizer and scheduler
    optimizer = AdamW(embedder.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Training metrics storage
    metrics_history = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
        "test_precision": [],
        "test_recall": [],
        "test_f1": []
    }

    def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
        model.train()
        total_loss = 0
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(dataloader, desc="Training", leave=False)
        for batch in progress_bar:
            # Unpack tuple batch: (text, is_conspiracy)
            texts, labels = batch
            labels = labels.long().to(device)  # Ensure labels are Long type
            
            optimizer.zero_grad()
            
            # Get embeddings/logits from model
            outputs = model(texts)
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            
            # Ensure logits have correct shape [batch_size, num_classes]
            if logits.dim() == 1 or logits.shape[-1] == 1:
                raise ValueError(f"Classifier output shape {logits.shape} is incorrect. Expected [batch_size, {num_labels}]")
            
            loss = criterion(logits, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(true_labels, predictions)
        return avg_loss, accuracy

    def evaluate(model, dataloader, criterion, device):
        model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)
        with torch.no_grad():
            for batch in progress_bar:
                # Unpack tuple batch: (text, is_conspiracy)
                texts, labels = batch
                labels = labels.long().to(device)  # Ensure labels are Long type
                
                outputs = model(texts)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                
                loss = criterion(logits, labels)
                total_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1)
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(true_labels, predictions, average='binary')
        conf_matrix = confusion_matrix(true_labels, predictions)
        
        return avg_loss, accuracy, precision, recall, f1, conf_matrix

    # Training loop
    print(f"Training on device: {device}")
    print(f"Training samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    best_f1 = 0.0
    for epoch in range(EPOCHS):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_acc = train_epoch(embedder, train_loader, optimizer, scheduler, criterion, device)
        print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
        
        # Evaluate
        test_loss, test_acc, test_prec, test_rec, test_f1, conf_mat = evaluate(embedder, test_loader, criterion, device)
        print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
        print(f"Test Precision: {test_prec:.4f}, Recall: {test_rec:.4f}, F1: {test_f1:.4f}")
        
        # Store metrics
        metrics_history["train_loss"].append(train_loss)
        metrics_history["train_accuracy"].append(train_acc)
        metrics_history["test_loss"].append(test_loss)
        metrics_history["test_accuracy"].append(test_acc)
        metrics_history["test_precision"].append(test_prec)
        metrics_history["test_recall"].append(test_rec)
        metrics_history["test_f1"].append(test_f1)
        
        # Save best model
        if test_f1 > best_f1:
            best_f1 = test_f1
            embedder.save(str(SAVE_DIR / "best_model.pt"))
            print(f"✓ Saved best model with F1: {best_f1:.4f}")

    # Save final model and metrics
    embedder.save(str(SAVE_DIR / "final_model.pt"))

    # Save metrics to JSON
    with open(SAVE_DIR / "metrics.json", 'w') as f:
        json.dump(metrics_history, f, indent=4)

    print(f"\n{'='*50}")
    print(f"Training completed!")
    print(f"Best F1 Score: {best_f1:.4f}")
    print(f"Models and metrics saved to: {SAVE_DIR}")
    print(f"{'='*50}")

    # Load best model and perform final evaluation
    print(f"\n{'='*50}")
    print(f"Loading best model for final evaluation...")
    print(f"{'='*50}")

    # Create a new embedder instance and load the best checkpoint
    best_embedder = BertEmbedder(checkpoint_path=str(SAVE_DIR / "best_model.pt"))
    best_embedder.to(device)

    # Final evaluation on train set
    print("\nFinal evaluation on TRAIN set:")
    train_loss, train_acc, train_prec, train_rec, train_f1, train_conf_mat = evaluate(best_embedder, train_loader, criterion, device)
    print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
    print(f"Train Precision: {train_prec:.4f}, Recall: {train_rec:.4f}, F1: {train_f1:.4f}")
    print(f"Train Confusion Matrix:\n{train_conf_mat}")

    # Final evaluation on test set
    print("\nFinal evaluation on TEST set:")
    test_loss, test_acc, test_prec, test_rec, test_f1, test_conf_mat = evaluate(best_embedder, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
    print(f"Test Precision: {test_prec:.4f}, Recall: {test_rec:.4f}, F1: {test_f1:.4f}")
    print(f"Test Confusion Matrix:\n{test_conf_mat}")

    # Save final evaluation metrics
    final_metrics = {
        "train": {
            "loss": train_loss,
            "accuracy": train_acc,
            "precision": train_prec,
            "recall": train_rec,
            "f1": train_f1,
            "confusion_matrix": train_conf_mat.tolist()
        },
        "test": {
            "loss": test_loss,
            "accuracy": test_acc,
            "precision": test_prec,
            "recall": test_rec,
            "f1": test_f1,
            "confusion_matrix": test_conf_mat.tolist()
        }
    }

    with open(SAVE_DIR / "final_evaluation.json", 'w') as f:
        json.dump(final_metrics, f, indent=4)

    print(f"\n{'='*50}")
    print(f"Final evaluation completed!")
    print(f"Results saved to: {SAVE_DIR / 'final_evaluation.json'}")
    print(f"{'='*50}")

if __name__ == "__main__":
    finetune_bert()