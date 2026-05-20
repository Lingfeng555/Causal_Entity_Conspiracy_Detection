import torch
import torch.nn as nn
import os
import random
import numpy as np
import json
import matplotlib.pyplot as plt

from src.Training_pipeline import TrainingPipeline
from src.dataset import TextDataset
from src.cefg.cefg import CEFG
from src.models.Embedder import BertEmbedder
from finetune_bert import finetune_bert
from torch.utils.data import DataLoader
trainer_name = "test"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 50
epochs = 10
lr = 1e-2
n_cores = os.cpu_count()

def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def test(texts: list[str]):
    embedder = BertEmbedder(device=device, # Use CPU for laptop acomodation
                            checkpoint_path="models/test_bert/best_model.pt"
                            )
    model = CEFG(
                       embedder=embedder, # almost always fixed
                       max_span_width=5, # Int interval [1, 10]
                       dropout_rate=0.15, # Float interval [0.0, 1.0]
                       num_hyperlink=7, # Int interval [1, 20]
                       num_span_type=4, # Int interval [1, 10]
                       entity_dim=16, # Int interval [4, 128]
                       hyperlink_features_dim=16, # Int interval [4, 128]
                       enricher_n_heads = 4, # Int interval [1, 16]
                       enricher_num_layers = 1, # Int interval [1, 8]
                       enricher_dim_feedforward = 2 * 16, # Int interval [1, 8] * entity_dim
                       enricher_use_cls = True, # Constant
                       enricher_max_len = 200, # Int interval [125, 200]
                       enricher_padding_value = 0.0, # Constand
                       hyper_link_classifier_hidden_dim = [], # List of int, decresing sizes from entity_dim to num_hyperlink
                       hyper_link_classifier_activation = nn.ELU(), # nn.Module [nn.elu(), nn.GELU(), nn.SiLU(), nn.LeakyReLU(), etc.]
                       gumbel_sigmoid_tau = 0, # Constant Decreasing by epoch [0.5 -> 0]
                       gumbel_sigmoid_hard = True, # Constant
                       hyper_graph_hidden_dim = 64, # Int interval [16, 128]
                       hyper_graph_out_dim = 64, # Int interval [16, 128]
                       hyper_graph_heads = 4, # Int interval [1, 16]
                       hyper_graph_dropout = 0.15, # Float interval [0.0, 1.0]
                       hgt_num_layers = 2, # Int interval [2, 8]
                       num_outputs = 1, # For BCEWithLogitsLoss
                       hyper_graph_feature_extractor='HyperHGT' # ['HyperGAT', 'HyperHGT']
                       )
    model.load(path="models/best_model.pt")

    classification = model.classify(texts)
    
    print(classification.detach().cpu().numpy().flatten())

    # Texts is a list of strings, and classification is a tensor of probabilities for each text, plot a bar chart
    probs = classification.detach().cpu().numpy().flatten()
    
    # Create heatmap colors based on probability values
    cmap = plt.cm.RdYlGn_r  # Red-Yellow-Green reversed (green=0, red=1)
    norm = plt.Normalize(vmin=0, vmax=1)
    colors = [cmap(norm(p)) for p in probs]
    
    plt.figure(figsize=(10, 14))
    plt.bar(range(len(texts)), probs, color=colors)
    plt.xticks(range(len(texts)), texts, rotation=90, ha='right')
    plt.xlabel('Textos')
    plt.ylabel('Probabilidad de que sea Conspiración')
    plt.title('Ejemplos de Clasificación de Conspiraciones')
    plt.tight_layout()
    plt.savefig('conspiracy_classification.png')
    plt.close()

if __name__ == "__main__":
    setup_seed(555)
    test([  ])

    