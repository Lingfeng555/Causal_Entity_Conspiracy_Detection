"""
Run causal experiments at different intervention points.

Tests WHERE the information spillover happens:
1. Post-GNN masking (previous): 88% need ≤1 node
2. Post-BERT masking (NEW): Mask after BERT, before Enricher/GNN  
3. Text-level removal: Remove from raw text before BERT

If Post-BERT shows similar spillover → BERT causes it
If Post-BERT shows larger effects → Enricher/GNN causes spillover
"""
import os
import sys
import torch
import torch.nn as nn
import random
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.cefg.cefg import CEFG
from src.models.Embedder import BertEmbedder
from src.dataset import TextDataset
from train_causal import (
    experiment_post_bert_masking,
    setup_seed
)

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
SEED = 42
N_CORES = os.cpu_count()


def main():
    setup_seed(SEED)
    
    print("="*70)
    print("EXPERIMENT: Post-BERT Entity Masking")
    print("="*70)
    print(f"Device: {device}")
    print("\nThis masks entity embeddings AFTER BERT but BEFORE Enricher/GNN.")
    print("Compare to post-GNN masking (88% need ≤1 node).\n")
    
    # Load cefg model
    print("Loading pre-trained cefg model...")
    
    embedder = BertEmbedder(
        device=device,
        checkpoint_path="models/test_bert/best_model.pt"
    )
    
    cefg_model = CEFG(
        embedder=embedder,
        max_span_width=5,
        dropout_rate=0.15,
        num_hyperlink=7,
        num_span_type=4,
        entity_dim=16,
        hyperlink_features_dim=16,
        enricher_n_heads=4,
        enricher_num_layers=1,
        enricher_dim_feedforward=32,
        enricher_use_cls=True,
        enricher_max_len=200,
        enricher_padding_value=0.0,
        hyper_link_classifier_hidden_dim=[],
        hyper_link_classifier_activation=nn.ELU(),
        gumbel_sigmoid_tau=0.5,
        gumbel_sigmoid_hard=True,
        hyper_graph_hidden_dim=64,
        hyper_graph_out_dim=64,
        hyper_graph_heads=4,
        hyper_graph_dropout=0.15,
        hgt_num_layers=2,
        num_outputs=1,
        hyper_graph_feature_extractor='HyperHGT'
    )
    
    cefg_model.load(path="models/best_model.pt")
    cefg_model.to(device)
    cefg_model.eval()
    print("cefg model loaded!")
    
    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = TextDataset(
        split="test", 
        language="en", 
        device=device,
        batch_size=BATCH_SIZE,
        n_process=N_CORES,
        normalization=False, 
        stemming=False,
        lemming=False,
        remove_stopwords=False,
        show_logs=False,
        token_limit=None,
        with_annotations=False
    )
    print(f"Test set size: {len(test_dataset)}")
    
    # ========== Run Post-BERT Masking Experiment ==========
    results = experiment_post_bert_masking(
        cefg_model=cefg_model,
        test_dataset=test_dataset,
        sample_ratio=0.20,  # 20% of test set
        max_samples=200
    )
    
    # Save results
    import json
    os.makedirs('results', exist_ok=True)
    
    summary = {
        'total_samples': len(results['entities_needed']),
        'total_entities': results['total_entities'],
        'empty_correct': results['empty_correct'],
        'one_entity_correct': results['one_entity_correct'],
        'pct_at_most_one': 100 * (results['empty_correct'] + results['one_entity_correct']) / len(results['entities_needed']) if results['entities_needed'] else 0,
        'mean_entities_needed': float(np.mean(results['entities_needed'])) if results['entities_needed'] else 0,
        'classification_flipped': results['classification_flipped'],
    }
    
    with open('results/post_bert_masking_experiment.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Results saved to: results/post_bert_masking_experiment.json")
    print("\nDone!")


if __name__ == "__main__":
    main()
