"""
Quick script to run the "nodes needed" experiment without full training.
Tests: How many nodes are needed for correct classification?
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
from train_causal import experiment_minimal_nodes_needed, setup_seed

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
SEED = 42
N_CORES = os.cpu_count()


def main():
    setup_seed(SEED)
    
    print("="*70)
    print("EXPERIMENT: Single Node Sufficiency Test")
    print("="*70)
    print(f"Device: {device}")
    
    # Load cefg model
    print("\nLoading pre-trained cefg model...")
    
    embedder = BertEmbedder(
        device=device,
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
    
    cefg_model.load(path="checkpoints/causal/model.pt")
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
    
    # Run the experiment!
    # Use 20% of test set or 300 samples max for a thorough analysis
    results = experiment_minimal_nodes_needed(
        cefg_model=cefg_model,
        test_dataset=test_dataset,
        sample_ratio=0.20,  # 20% of test set
        max_samples=300
    )
    
    # Save detailed results
    import json
    results_to_save = {
        'nodes_needed': results['nodes_needed'],
        'total_nodes': results['total_nodes'],
        'fraction_needed': results['fraction_needed'],
        'empty_correct': results['empty_correct'],
        'one_node_correct': results['one_node_correct'],
        'all_nodes_needed': results['all_nodes_needed'],
        'never_correct': results['never_correct'],
        'baseline_wrong': results['baseline_wrong'],
        'summary': {
            'mean_nodes_needed': float(np.mean(results['nodes_needed'])),
            'median_nodes_needed': float(np.median(results['nodes_needed'])),
            'std_nodes_needed': float(np.std(results['nodes_needed'])),
            'pct_zero_nodes': 100 * results['empty_correct'] / len(results['nodes_needed']),
            'pct_one_node': 100 * results['one_node_correct'] / len(results['nodes_needed']),
            'pct_at_most_one': 100 * (results['empty_correct'] + results['one_node_correct']) / len(results['nodes_needed']),
            'pct_all_nodes': 100 * results['all_nodes_needed'] / len(results['nodes_needed']),
            'pct_baseline_wrong': 100 * results['baseline_wrong'] / len(results['nodes_needed']),
        }
    }
    
    os.makedirs('results', exist_ok=True)
    with open('results/nodes_needed_experiment.json', 'w') as f:
        json.dump(results_to_save, f, indent=2)
    print(f"\n✓ Detailed results saved to: results/nodes_needed_experiment.json")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
