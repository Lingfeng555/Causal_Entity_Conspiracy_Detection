import torch
import torch.nn as nn
import os
import random
import numpy as np
import optuna

from src.Training_pipeline import TrainingPipeline
from src.dataset import TextDataset
from src.cefg.cefg import CEFG
from src.models.Embedder import BertEmbedder
from src.Optimizer import Optimizer

from finetune_bert import finetune_bert
trainer_name = "test"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 64
epochs = 5
lr = 1e-4
n_trials = 1000
n_cores = os.cpu_count()

def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    embedder = BertEmbedder(device= device, # Use CPU for laptop acomodation
                            checkpoint_path="models/finetuned_bert/best_model.pt"
                            )
    print("Embedder loaded in device:", embedder.model.device)
    print("Embedder loaded in device:", embedder.model.device)

    train_dataset = TextDataset(split="train", 
                          language="en", 
                          device=device,
                          batch_size=batch_size,
                          n_process=n_cores,
                          normalization=False, 
                          stemming=False,
                          lemming=False,
                          remove_stopwords=False,
                          show_logs=False,
                          token_limit=None, # No checkear longitud de tokens
                          with_annotations=False
                          )
    test_dataset = TextDataset(split="test", 
                          language="en", 
                          device=device,
                          batch_size=batch_size,
                          n_process=n_cores,
                          normalization=False, 
                          stemming=False,
                          lemming=False,
                          remove_stopwords=False,
                          show_logs=False,
                          token_limit=None, # No checkear longitud de tokens
                          with_annotations=False
                          )
    val_dataset = TextDataset(split="val", 
                          language="en", 
                          device=device,
                          batch_size=batch_size,
                          n_process=n_cores,
                          normalization=False, 
                          stemming=False,
                          lemming=False,
                          remove_stopwords=False,
                          show_logs=False,
                          token_limit=None, # No checkear longitud de tokens
                          with_annotations=False
                          )
    
    optimizer = Optimizer(
        train_dataset=train_dataset,
        test_dataset=val_dataset,
        val_dataset=test_dataset,
        embedder=embedder,
        study_name=trainer_name,
        seed=555,
        epochs=epochs,
        learning_rate=lr,
    )
    optimizer.optimize(n_trials=n_trials)

if __name__ == "__main__":
    setup_seed(555)
    main()

    