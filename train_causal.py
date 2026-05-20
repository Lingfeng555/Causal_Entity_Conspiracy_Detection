"""
Train HyperSCI to find causal contributions of nodes in cefg's hypergraph.

Pipeline:
1. cefg extracts entities and builds hypergraph
2. cefg classifies document (conspiracy vs critical)
3. HyperSCI learns which nodes causally contribute to the classification

Ground truth generation (Leave-One-Out):
- Y(1) = P(conspiracy | node present) = baseline cefg output
- Y(0) = P(conspiracy | node removed) = cefg output with node masked
- ITE = Y(1) - Y(0) = causal contribution of each node
"""

import os
import random
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from matplotlib.lines import Line2D

from src.cefg.cefg import CEFG
from src.models.Embedder import BertEmbedder
from src.models.HyperSCI.Model import HyperSCI
from src.models.HyperSCI import train_causal as hyper_train
from src.models.HyperSCI import utils as hyper_utils
from src.dataset import TextDataset

import wandb

# ============================================================================
# Configuration
# ============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 2
LR = 1e-3
SEED = 42
N_CORES = os.cpu_count()

# HyperSCI hyperparameters
H_DIM = 64
G_DIM = 64
N_OUT = 1
NUM_GNN_LAYER = 2
ENCODER = 'gat'
SKIP = '23'
DROPOUT = 0.1
ALPHA_BALANCE = 1e-2  # Weight for wasserstein balancing loss


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def extract_hyperedge_index(batched_hypergraphs):
    """
    Extract hyperedge_index from PyG HeteroData Batch.
    Returns: hyperedge_index [2, E], entity_batch [N_total]
    """
    entity_batch = batched_hypergraphs['entity'].batch
    edge_key = ('entity', 'incidence', 'hyperedge')
    
    if edge_key in batched_hypergraphs.edge_index_dict:
        hyperedge_index = batched_hypergraphs.edge_index_dict[edge_key]
    else:
        num_entities = batched_hypergraphs['entity'].x.size(0)
        hyperedge_index = torch.stack([
            torch.arange(num_entities, device=entity_batch.device),
            torch.zeros(num_entities, dtype=torch.long, device=entity_batch.device)
        ], dim=0)
    
    return hyperedge_index, entity_batch


@torch.no_grad()
def compute_ground_truth_counterfactuals(cefg_model, batched_hypergraphs, entity_batch):
    """
    Compute ground truth Y(1) and Y(0) for each node using Leave-One-Out.
    
    Y(1) = P(conspiracy | all nodes present) - baseline
    Y(0) = P(conspiracy | this node masked) - counterfactual
    
    Returns:
        y1_true: [N_total] - baseline probability for each node's document
        y0_true: [N_total] - counterfactual probability with node removed
        treatments: [N_total] - treatment assignment (random 50/50 for balancing)
    """
    entity_features = batched_hypergraphs['entity'].x
    num_entities = entity_features.size(0)
    
    # Baseline: all nodes present
    baseline_logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=batched_hypergraphs.x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    baseline_probs = torch.sigmoid(baseline_logits).squeeze(-1)  # [B]
    
    # Y(1) for each node = baseline prob of its document
    y1_true = baseline_probs[entity_batch]  # [N_total]
    
    # Y(0) for each node = prob with that node masked
    y0_true = torch.zeros(num_entities, device=entity_features.device)
    
    for i in range(num_entities):
        # Mask node i by zeroing its features
        masked_features = entity_features.clone()
        masked_features[i] = 0.0
        
        # Create masked x_dict
        masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
        masked_x_dict['entity'] = masked_features
        
        # Re-run classifier
        masked_logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        masked_probs = torch.sigmoid(masked_logits).squeeze(-1)
        
        # Y(0) = prob of this node's document with node masked
        doc_idx = entity_batch[i]
        y0_true[i] = masked_probs[doc_idx]
    
    # Treatment: 50/50 random split for representation balancing
    treatments = torch.ones(num_entities, device=entity_features.device)
    num_control = num_entities // 2
    control_indices = torch.randperm(num_entities)[:num_control]
    treatments[control_indices] = 0.0
    
    return y1_true, y0_true, treatments


def compute_loss(y1_true, y0_true, treatments, results, idx_select, alpha_balance=1e-2):
    """
    Wrapper around HyperSCI's compute_loss.
    Adapts our format to match HyperSCI's expected Y_true format.
    """
    Y_true = (y0_true, y1_true)  # HyperSCI expects (y0, y1) tuple
    idx_trn = idx_select  # Use same indices for training
    
    return hyper_train.compute_loss(Y_true, treatments, results, idx_trn, idx_select, device)


def evaluate(y1_true, y0_true, treatments, results, idx_select):
    """
    Wrapper around HyperSCI's evaluate.
    """
    Y_true = (y0_true, y1_true)
    idx_trn = idx_select
    
    eval_results = hyper_train.evaluate(Y_true, treatments, results, idx_trn, idx_select, keep_orin_ite=True)
    
    # Also return ite_true for consistency
    eval_results['ite_true'] = y1_true - y0_true
    
    return eval_results


class CausalTrainer:
    """Trainer for HyperSCI on cefg hypergraphs."""
    
    def __init__(
        self,
        cefg_model: CEFG,
        causal_model: HyperSCI,
        train_dataset: TextDataset,
        test_dataset: TextDataset,
        lr: float = 1e-3,
        alpha_balance: float = 1e-2,
    ):
        self.device = device
        self.cefg_model = cefg_model.to(device)
        self.causal_model = causal_model.to(device)
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.alpha_balance = alpha_balance
        
        # Freeze cefg - we only train HyperSCI
        for param in self.cefg_model.parameters():
            param.requires_grad = False
        self.cefg_model.eval()
        
        # Only train causal model
        self.optimizer = AdamW(self.causal_model.parameters(), lr=lr, weight_decay=1e-5)
    
    def train_epoch(self, dataloader, epoch):
        """Train for one epoch."""
        self.causal_model.train()
        
        total_loss = 0.0
        total_outcome = 0.0
        total_balance = 0.0
        all_pehe = []
        
        pbar = tqdm(dataloader, desc=f"Train Epoch {epoch+1}")
        
        for batch in pbar:
            texts, labels = batch
            
            # Get cefg outputs (frozen)
            with torch.no_grad():
                ret = self.cefg_model(texts)
                y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
            
            # Extract features and structure
            entity_features = batched_hypergraphs['entity'].x
            hyperedge_index, entity_batch = extract_hyperedge_index(batched_hypergraphs)
            
            if entity_features.size(0) == 0:
                continue
            
            # Compute ground truth counterfactuals (LOO)
            with torch.no_grad():
                y1_true, y0_true, treatments = compute_ground_truth_counterfactuals(
                    self.cefg_model, batched_hypergraphs, entity_batch
                )
            
            # Forward through causal model
            results = self.causal_model(entity_features, treatments, hyperedge_index)
            
            # Compute loss using HyperSCI's loss function
            idx_select = torch.arange(entity_features.size(0), device=device)
            losses = compute_loss(y1_true, y0_true, treatments, results, idx_select, self.alpha_balance)
            
            # Backward
            self.optimizer.zero_grad()
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(self.causal_model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Track metrics
            total_loss += losses['loss'].item()
            total_outcome += losses['loss_y'].item()
            total_balance += losses['loss_b'].item()
            
            # Evaluate using HyperSCI's evaluate
            with torch.no_grad():
                eval_results = evaluate(y1_true, y0_true, treatments, results, idx_select)
                all_pehe.append(eval_results['pehe'])
            
            pbar.set_postfix({
                'loss': f"{losses['loss'].item():.4f}",
                'pehe': f"{eval_results['pehe']:.4f}",
            })
        
        n_batches = len(dataloader)
        return {
            'loss': total_loss / n_batches,
            'loss_y': total_outcome / n_batches,
            'loss_b': total_balance / n_batches,
            'pehe': np.mean(all_pehe),
        }
    
    @torch.no_grad()
    def evaluate(self, dataloader, desc="Eval"):
        """Evaluate on a dataset."""
        self.causal_model.eval()
        
        all_ite_pred = []
        all_ite_true = []
        total_loss = 0.0
        
        for batch in tqdm(dataloader, desc=desc):
            texts, labels = batch
            
            ret = self.cefg_model(texts)
            y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
            
            entity_features = batched_hypergraphs['entity'].x
            hyperedge_index, entity_batch = extract_hyperedge_index(batched_hypergraphs)
            
            if entity_features.size(0) == 0:
                continue
            
            # Ground truth
            y1_true, y0_true, treatments = compute_ground_truth_counterfactuals(
                self.cefg_model, batched_hypergraphs, entity_batch
            )
            
            # Predict
            results = self.causal_model(entity_features, treatments, hyperedge_index)
            
            # Loss using HyperSCI's loss
            idx_select = torch.arange(entity_features.size(0), device=device)
            losses = compute_loss(y1_true, y0_true, treatments, results, idx_select, self.alpha_balance)
            total_loss += losses['loss'].item()
            
            # Evaluate using HyperSCI's evaluate
            eval_results = evaluate(y1_true, y0_true, treatments, results, idx_select)
            all_ite_pred.extend(eval_results['ITE_pred'].detach().cpu().numpy())
            all_ite_true.extend(eval_results['ite_true'].detach().cpu().numpy())
        
        # Aggregate metrics
        ite_pred = np.array(all_ite_pred)
        ite_true = np.array(all_ite_true)
        
        pehe = np.sqrt(np.mean((ite_pred - ite_true) ** 2))
        ate = np.abs(np.mean(ite_pred) - np.mean(ite_true))
        
        return {
            'loss': total_loss / len(dataloader),
            'pehe': pehe,
            'ate': ate,
            'ite_pred': ite_pred,
            'ite_true': ite_true,
        }
    
    def train(self, epochs, batch_size=16):
        """Full training loop."""
        train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True,
            collate_fn=lambda x: (list(zip(*x))[0], torch.tensor(list(zip(*x))[1]))
        )
        test_loader = DataLoader(
            self.test_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=lambda x: (list(zip(*x))[0], torch.tensor(list(zip(*x))[1]))
        )
        
        best_pehe = float('inf')
        
        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Evaluate
            test_metrics = self.evaluate(test_loader, desc=f"Test Epoch {epoch+1}")
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"  Train: loss={train_metrics['loss']:.4f}, pehe={train_metrics['pehe']:.4f}")
            print(f"  Test:  loss={test_metrics['loss']:.4f}, pehe={test_metrics['pehe']:.4f}, ate={test_metrics['ate']:.4f}")
            
            # Log to wandb
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_metrics['loss'],
                'train_pehe': train_metrics['pehe'],
                'test_loss': test_metrics['loss'],
                'test_pehe': test_metrics['pehe'],
                'test_ate': test_metrics['ate'],
            })
            
            # Save best model
            if test_metrics['pehe'] < best_pehe:
                best_pehe = test_metrics['pehe']
                torch.save(self.causal_model.state_dict(), 'checkpoints/causal/best_model.pt')
                print(f"  -> New best PEHE: {best_pehe:.4f}")
        
        return test_metrics


@torch.no_grad()
def analyze_sample(cefg_model, causal_model, text):
    """
    Analyze a single text and return node-level causal contributions.
    """
    cefg_model.eval()
    causal_model.eval()
    
    ret = cefg_model([text])
    y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
    
    entity_features = batched_hypergraphs['entity'].x
    hyperedge_index, entity_batch = extract_hyperedge_index(batched_hypergraphs)
    
    if entity_features.size(0) == 0:
        return {'error': 'No entities found'}
    
    # Get ground truth ITEs
    y1_true, y0_true, _ = compute_ground_truth_counterfactuals(
        cefg_model, batched_hypergraphs, entity_batch
    )
    
    # Get predicted ITEs (use treatment=1 for all nodes to get y1_pred)
    treatments = torch.ones(entity_features.size(0), device=device)
    results = causal_model(entity_features, treatments, hyperedge_index)
    
    ite_pred = results['y1_pred'] - results['y0_pred']
    ite_true = y1_true - y0_true
    print(f"ITE stats: mean={ite_true.mean():.4f}, std={ite_true.std():.4f}, min={ite_true.min():.4f}, max={ite_true.max():.4f}")
    
    # Get entity texts
    entity_texts = entities_info.get('candidate_spans', [[]])[0]
    
    # Build results
    classification_prob = torch.sigmoid(y_clf).item()
    
    results_list = []
    for i in range(len(ite_pred)):
        entity_text = ' '.join(entity_texts[i]) if i < len(entity_texts) else f"Entity_{i}"
        results_list.append({
            'entity': entity_text,
            'ite_pred': ite_pred[i].item(),
            'ite_true': ite_true[i].item(),
            'importance': abs(ite_pred[i].item()),
        })
    
    # Sort by importance
    results_list.sort(key=lambda x: x['importance'], reverse=True)
    
    return {
        'classification_prob': classification_prob,
        'predicted_class': 'CONSPIRACY' if classification_prob > 0.5 else 'CRITICAL',
        'entities': results_list,
    }


@torch.no_grad()
def find_minimal_subgraph(cefg_model, text, true_label, strategy='greedy_add'):
    """
    Find the minimal subgraph that maintains correct classification.
    
    Args:
        cefg_model: The cefg model
        text: Input text
        true_label: 1 for CONSPIRACY, 0 for CRITICAL
        strategy: 'greedy_add' (start empty, add nodes) or 'greedy_remove' (start full, remove nodes)
    
    Returns:
        Dictionary with minimal subgraph info
    """
    cefg_model.eval()
    
    ret = cefg_model([text])
    y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
    
    entity_features = batched_hypergraphs['entity'].x
    num_entities = entity_features.size(0)
    
    if num_entities == 0:
        return {'error': 'No entities found'}
    
    # Get entity texts
    entity_texts = entities_info.get('candidate_spans', [[]])[0]
    entity_names = [' '.join(entity_texts[i]) if i < len(entity_texts) else f"Entity_{i}" 
                   for i in range(num_entities)]
    
    # Baseline probability
    baseline_logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=batched_hypergraphs.x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    baseline_prob = torch.sigmoid(baseline_logits).item()
    baseline_pred = 1 if baseline_prob > 0.5 else 0
    
    print(f"\nBaseline: prob={baseline_prob:.4f}, pred={'CONSPIRACY' if baseline_pred else 'CRITICAL'}")
    print(f"True label: {'CONSPIRACY' if true_label else 'CRITICAL'}")
    print(f"Total entities: {num_entities}")
    
    # Compute importance scores using LOO
    importance_scores = []
    for i in range(num_entities):
        masked_features = entity_features.clone()
        masked_features[i] = 0.0
        
        masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
        masked_x_dict['entity'] = masked_features
        
        masked_logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        masked_prob = torch.sigmoid(masked_logits).item()
        
        # Importance = how much removing this node changes the output
        importance = abs(baseline_prob - masked_prob)
        importance_scores.append((i, importance, entity_names[i]))
    
    # Sort by importance (highest first)
    importance_scores.sort(key=lambda x: x[1], reverse=True)
    
    if strategy == 'greedy_add':
        # Start with all nodes masked, add most important nodes until correct
        return _greedy_add(cefg_model, batched_hypergraphs, entity_features, 
                          importance_scores, true_label, entity_names)
    else:
        # Start with all nodes, remove least important until wrong
        return _greedy_remove(cefg_model, batched_hypergraphs, entity_features,
                             importance_scores, true_label, entity_names)


def _greedy_add(cefg_model, batched_hypergraphs, entity_features, importance_scores, 
                true_label, entity_names):
    """Add nodes one by one (most important first) until correct classification."""
    num_entities = entity_features.size(0)
    selected_nodes = set()
    history = []
    
    # Start with all masked (zero features)
    masked_features = torch.zeros_like(entity_features)
    
    # Check empty graph
    masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
    masked_x_dict['entity'] = masked_features
    
    logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=masked_x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    prob = torch.sigmoid(logits).item()
    pred = 1 if prob > 0.5 else 0
    
    history.append({
        'step': 0,
        'nodes_selected': 0,
        'prob': prob,
        'pred': pred,
        'correct': pred == true_label,
        'added': None
    })
    
    print(f"\nStep 0: Empty graph -> prob={prob:.4f}, pred={'CONSPIRACY' if pred else 'CRITICAL'}")
    
    # Add nodes one by one (most important first)
    for step, (node_idx, importance, node_name) in enumerate(importance_scores, 1):
        selected_nodes.add(node_idx)
        
        # Unmask this node
        masked_features[node_idx] = entity_features[node_idx]
        masked_x_dict['entity'] = masked_features
        
        logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        prob = torch.sigmoid(logits).item()
        pred = 1 if prob > 0.5 else 0
        correct = pred == true_label
        
        history.append({
            'step': step,
            'nodes_selected': len(selected_nodes),
            'prob': prob,
            'pred': pred,
            'correct': correct,
            'added': node_name
        })
        
        print(f"Step {step}: Add '{node_name}' (imp={importance:.4f}) -> prob={prob:.4f}, {'✓' if correct else '✗'}")
        
        if correct:
            print(f"\n✓ MINIMAL SUBGRAPH FOUND: {len(selected_nodes)}/{num_entities} nodes ({100*len(selected_nodes)/num_entities:.1f}%)")
            break
    
    # Get the minimal nodes
    minimal_nodes = [entity_names[i] for i in selected_nodes]
    
    return {
        'strategy': 'greedy_add',
        'minimal_nodes': minimal_nodes,
        'num_minimal': len(selected_nodes),
        'num_total': num_entities,
        'compression': 1 - len(selected_nodes) / num_entities,
        'history': history,
        'final_prob': prob,
        'final_correct': pred == true_label,
    }


def _greedy_remove(cefg_model, batched_hypergraphs, entity_features, importance_scores,
                   true_label, entity_names):
    """Remove nodes one by one (least important first) until wrong classification."""
    num_entities = entity_features.size(0)
    
    # Reverse order - remove least important first
    removal_order = list(reversed(importance_scores))
    
    removed_nodes = set()
    history = []
    
    # Start with all nodes
    masked_features = entity_features.clone()
    
    logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=batched_hypergraphs.x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    prob = torch.sigmoid(logits).item()
    pred = 1 if prob > 0.5 else 0
    
    history.append({
        'step': 0,
        'nodes_remaining': num_entities,
        'prob': prob,
        'pred': pred,
        'correct': pred == true_label,
        'removed': None
    })
    
    print(f"\nStep 0: Full graph -> prob={prob:.4f}, pred={'CONSPIRACY' if pred else 'CRITICAL'}")
    
    last_correct_state = {
        'remaining_nodes': set(range(num_entities)),
        'prob': prob
    }
    
    # Remove nodes one by one (least important first)
    for step, (node_idx, importance, node_name) in enumerate(removal_order, 1):
        removed_nodes.add(node_idx)
        
        # Mask this node
        masked_features[node_idx] = 0.0
        
        masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
        masked_x_dict['entity'] = masked_features
        
        logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        prob = torch.sigmoid(logits).item()
        pred = 1 if prob > 0.5 else 0
        correct = pred == true_label
        
        history.append({
            'step': step,
            'nodes_remaining': num_entities - len(removed_nodes),
            'prob': prob,
            'pred': pred,
            'correct': correct,
            'removed': node_name
        })
        
        print(f"Step {step}: Remove '{node_name}' (imp={importance:.4f}) -> prob={prob:.4f}, {'✓' if correct else '✗'}")
        
        if correct:
            last_correct_state = {
                'remaining_nodes': set(range(num_entities)) - removed_nodes,
                'prob': prob
            }
        else:
            # Classification flipped - previous state was minimal
            print(f"\n✓ MINIMAL SUBGRAPH: {len(last_correct_state['remaining_nodes'])}/{num_entities} nodes ({100*len(last_correct_state['remaining_nodes'])/num_entities:.1f}%)")
            break
    
    remaining = last_correct_state['remaining_nodes']
    minimal_nodes = [entity_names[i] for i in remaining]
    
    return {
        'strategy': 'greedy_remove',
        'minimal_nodes': minimal_nodes,
        'num_minimal': len(remaining),
        'num_total': num_entities,
        'compression': 1 - len(remaining) / num_entities,
        'history': history,
        'final_prob': last_correct_state['prob'],
        'final_correct': True,
    }


# ============================================================================
# Hyperedge-based Causal Analysis
# ============================================================================

@torch.no_grad()
def compute_hyperedge_importance(cefg_model, batched_hypergraphs):
    """
    Compute importance of each hyperedge using Leave-One-Out.
    
    Returns:
        importance_scores: List of (hyperedge_idx, importance, connected_entities)
        baseline_prob: Baseline classification probability
    """
    hyperedge_features = batched_hypergraphs['hyperedge'].x
    num_hyperedges = hyperedge_features.size(0)
    
    if num_hyperedges == 0:
        return [], 0.5
    
    # Baseline: all hyperedges present
    baseline_logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=batched_hypergraphs.x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    baseline_prob = torch.sigmoid(baseline_logits).item()
    
    # Get edge indices to find which entities each hyperedge connects
    edge_key = ('entity', 'incidence', 'hyperedge')
    if edge_key in batched_hypergraphs.edge_index_dict:
        edge_index = batched_hypergraphs.edge_index_dict[edge_key]
        entity_indices = edge_index[0]  # [M]
        hyperedge_indices = edge_index[1]  # [M]
    else:
        return [], baseline_prob
    
    importance_scores = []
    
    for h_idx in range(num_hyperedges):
        # Mask hyperedge h_idx by zeroing its features
        masked_features = hyperedge_features.clone()
        masked_features[h_idx] = 0.0
        
        masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
        masked_x_dict['hyperedge'] = masked_features
        
        # Re-run classifier
        masked_logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        masked_prob = torch.sigmoid(masked_logits).item()
        
        # Importance = change in output
        importance = abs(baseline_prob - masked_prob)
        
        # Find connected entities
        connected_mask = hyperedge_indices == h_idx
        connected_entities = entity_indices[connected_mask].tolist()
        
        importance_scores.append((h_idx, importance, connected_entities))
    
    # Sort by importance
    importance_scores.sort(key=lambda x: x[1], reverse=True)
    
    return importance_scores, baseline_prob


@torch.no_grad()
def find_minimal_hyperedges(cefg_model, text, true_label, strategy='greedy_add'):
    """
    Find the minimal set of hyperedges that maintains correct classification.
    
    Args:
        cefg_model: The cefg model
        text: Input text
        true_label: 1 for CONSPIRACY, 0 for CRITICAL
        strategy: 'greedy_add' (start empty, add hyperedges) or 'greedy_remove' (start full, remove)
    
    Returns:
        Dictionary with minimal hyperedges info
    """
    cefg_model.eval()
    
    ret = cefg_model([text])
    y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
    
    hyperedge_features = batched_hypergraphs['hyperedge'].x
    num_hyperedges = hyperedge_features.size(0)
    
    if num_hyperedges == 0:
        return {'error': 'No hyperedges found'}
    
    # Get entity names for reference
    entity_texts = entities_info.get('candidate_spans', [[]])[0]
    num_entities = batched_hypergraphs['entity'].x.size(0)
    entity_names = [' '.join(entity_texts[i]) if i < len(entity_texts) else f"E{i}" 
                   for i in range(num_entities)]
    
    # Compute importance scores
    importance_scores, baseline_prob = compute_hyperedge_importance(cefg_model, batched_hypergraphs)
    baseline_pred = 1 if baseline_prob > 0.5 else 0
    
    print(f"\nBaseline: prob={baseline_prob:.4f}, pred={'CONSPIRACY' if baseline_pred else 'CRITICAL'}")
    print(f"True label: {'CONSPIRACY' if true_label else 'CRITICAL'}")
    print(f"Total hyperedges: {num_hyperedges}")
    
    # Create hyperedge descriptions (which entities they connect)
    def hyperedge_desc(h_idx, connected_entities):
        if len(connected_entities) == 0:
            return f"HE{h_idx}(empty)"
        entity_strs = [entity_names[e][:15] for e in connected_entities[:3]]
        if len(connected_entities) > 3:
            entity_strs.append(f"+{len(connected_entities)-3}more")
        return f"HE{h_idx}({', '.join(entity_strs)})"
    
    if strategy == 'greedy_add':
        return _greedy_add_hyperedges(cefg_model, batched_hypergraphs, hyperedge_features,
                                      importance_scores, true_label, hyperedge_desc, entity_names)
    else:
        return _greedy_remove_hyperedges(cefg_model, batched_hypergraphs, hyperedge_features,
                                         importance_scores, true_label, hyperedge_desc, entity_names)


def _greedy_add_hyperedges(cefg_model, batched_hypergraphs, hyperedge_features,
                           importance_scores, true_label, hyperedge_desc, entity_names):
    """Add hyperedges one by one (most important first) until correct classification."""
    num_hyperedges = hyperedge_features.size(0)
    selected_hyperedges = set()
    history = []
    
    # Start with all masked (zero features)
    masked_features = torch.zeros_like(hyperedge_features)
    
    masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
    masked_x_dict['hyperedge'] = masked_features
    
    logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=masked_x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    prob = torch.sigmoid(logits).item()
    pred = 1 if prob > 0.5 else 0
    
    history.append({
        'step': 0,
        'hyperedges_selected': 0,
        'prob': prob,
        'pred': pred,
        'correct': pred == true_label,
        'added': None
    })
    
    print(f"\nStep 0: No hyperedges -> prob={prob:.4f}, pred={'CONSPIRACY' if pred else 'CRITICAL'}")
    
    # Add hyperedges one by one (most important first)
    for step, (h_idx, importance, connected_entities) in enumerate(importance_scores, 1):
        selected_hyperedges.add(h_idx)
        
        # Unmask this hyperedge
        masked_features[h_idx] = hyperedge_features[h_idx]
        masked_x_dict['hyperedge'] = masked_features
        
        logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        prob = torch.sigmoid(logits).item()
        pred = 1 if prob > 0.5 else 0
        correct = pred == true_label
        
        desc = hyperedge_desc(h_idx, connected_entities)
        history.append({
            'step': step,
            'hyperedges_selected': len(selected_hyperedges),
            'prob': prob,
            'pred': pred,
            'correct': correct,
            'added': desc,
            'connected_entities': connected_entities
        })
        
        print(f"Step {step}: Add {desc} (imp={importance:.4f}) -> prob={prob:.4f}, {'✓' if correct else '✗'}")
        
        if correct:
            print(f"\n✓ MINIMAL HYPEREDGES: {len(selected_hyperedges)}/{num_hyperedges} ({100*len(selected_hyperedges)/num_hyperedges:.1f}%)")
            break
    
    # Get minimal hyperedges info
    minimal_info = []
    for h_idx, imp, connected in importance_scores:
        if h_idx in selected_hyperedges:
            minimal_info.append({
                'hyperedge_idx': h_idx,
                'importance': imp,
                'connected_entities': [entity_names[e] for e in connected]
            })
    
    return {
        'strategy': 'greedy_add',
        'minimal_hyperedges': minimal_info,
        'num_minimal': len(selected_hyperedges),
        'num_total': num_hyperedges,
        'compression': 1 - len(selected_hyperedges) / num_hyperedges,
        'history': history,
        'final_prob': prob,
        'final_correct': pred == true_label,
        'importance_scores': importance_scores,
    }


def _greedy_remove_hyperedges(cefg_model, batched_hypergraphs, hyperedge_features,
                              importance_scores, true_label, hyperedge_desc, entity_names):
    """Remove hyperedges one by one (least important first) until wrong classification."""
    num_hyperedges = hyperedge_features.size(0)
    
    # Reverse order - remove least important first
    removal_order = list(reversed(importance_scores))
    
    removed_hyperedges = set()
    history = []
    
    # Start with all hyperedges
    masked_features = hyperedge_features.clone()
    
    logits, _ = cefg_model.hyper_graph_classifier(
        x_dict=batched_hypergraphs.x_dict,
        edge_index_dict=batched_hypergraphs.edge_index_dict,
        batch_dict=batched_hypergraphs.batch_dict
    )
    prob = torch.sigmoid(logits).item()
    pred = 1 if prob > 0.5 else 0
    
    history.append({
        'step': 0,
        'hyperedges_remaining': num_hyperedges,
        'prob': prob,
        'pred': pred,
        'correct': pred == true_label,
        'removed': None
    })
    
    print(f"\nStep 0: All hyperedges -> prob={prob:.4f}, pred={'CONSPIRACY' if pred else 'CRITICAL'}")
    
    last_correct_state = {
        'remaining_hyperedges': set(range(num_hyperedges)),
        'prob': prob
    }
    
    # Remove hyperedges one by one (least important first)
    for step, (h_idx, importance, connected_entities) in enumerate(removal_order, 1):
        removed_hyperedges.add(h_idx)
        
        # Mask this hyperedge
        masked_features[h_idx] = 0.0
        
        masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
        masked_x_dict['hyperedge'] = masked_features
        
        logits, _ = cefg_model.hyper_graph_classifier(
            x_dict=masked_x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        prob = torch.sigmoid(logits).item()
        pred = 1 if prob > 0.5 else 0
        correct = pred == true_label
        
        desc = hyperedge_desc(h_idx, connected_entities)
        history.append({
            'step': step,
            'hyperedges_remaining': num_hyperedges - len(removed_hyperedges),
            'prob': prob,
            'pred': pred,
            'correct': correct,
            'removed': desc
        })
        
        print(f"Step {step}: Remove {desc} (imp={importance:.4f}) -> prob={prob:.4f}, {'✓' if correct else '✗'}")
        
        if correct:
            last_correct_state = {
                'remaining_hyperedges': set(range(num_hyperedges)) - removed_hyperedges,
                'prob': prob
            }
        else:
            print(f"\n✓ MINIMAL HYPEREDGES: {len(last_correct_state['remaining_hyperedges'])}/{num_hyperedges} ({100*len(last_correct_state['remaining_hyperedges'])/num_hyperedges:.1f}%)")
            break
    
    remaining = last_correct_state['remaining_hyperedges']
    
    # Get minimal hyperedges info
    minimal_info = []
    for h_idx, imp, connected in importance_scores:
        if h_idx in remaining:
            minimal_info.append({
                'hyperedge_idx': h_idx,
                'importance': imp,
                'connected_entities': [entity_names[e] for e in connected]
            })
    
    return {
        'strategy': 'greedy_remove',
        'minimal_hyperedges': minimal_info,
        'num_minimal': len(remaining),
        'num_total': num_hyperedges,
        'compression': 1 - len(remaining) / num_hyperedges,
        'history': history,
        'final_prob': last_correct_state['prob'],
        'final_correct': True,
        'importance_scores': importance_scores,
    }


# ============================================================================
# Visualization Functions
# ============================================================================

def visualize_hypergraph_comparison(cefg_model, text, true_label, minimal_result, 
                                     importance_scores, save_path=None, sample_idx=0):
    """
    Create a side-by-side visualization of full hypergraph vs minimal subgraph.
    
    Args:
        cefg_model: The cefg model
        text: Input text
        true_label: 1 for CONSPIRACY, 0 for CRITICAL
        minimal_result: Result from find_minimal_subgraph
        importance_scores: List of (node_idx, importance, node_name) tuples
        save_path: Path to save the figure
        sample_idx: Index for naming the file
    """
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Get data from minimal_result
    num_total = minimal_result['num_total']
    minimal_node_names = set(minimal_result['minimal_nodes'])
    compression = minimal_result['compression']
    final_prob = minimal_result['final_prob']
    
    # Create importance lookup
    importance_dict = {name: imp for _, imp, name in importance_scores}
    node_names = [name for _, _, name in sorted(importance_scores, key=lambda x: x[0])]
    
    # Normalize importance for color mapping
    max_imp = max(imp for _, imp, _ in importance_scores) if importance_scores else 1
    min_imp = min(imp for _, imp, _ in importance_scores) if importance_scores else 0
    
    # Colors
    cmap = plt.cm.RdYlGn_r  # Red (high importance) to Green (low importance)
    
    def draw_hypergraph(ax, title, show_all=True, highlight_minimal=False):
        """Draw hypergraph on given axis."""
        G = nx.Graph()
        
        # Add entity nodes
        for i, name in enumerate(node_names):
            is_minimal = name in minimal_node_names
            if show_all or is_minimal:
                G.add_node(f"E{i}", label=name, node_type='entity', 
                          importance=importance_dict.get(name, 0),
                          is_minimal=is_minimal)
        
        # Add a central "Document" node to connect entities (simplified hypergraph view)
        G.add_node("DOC", label="Document", node_type='document', importance=0, is_minimal=True)
        
        # Connect entities to document
        for i, name in enumerate(node_names):
            is_minimal = name in minimal_node_names
            if show_all or is_minimal:
                G.add_edge(f"E{i}", "DOC")
        
        if len(G.nodes()) == 0:
            ax.text(0.5, 0.5, "No nodes to display", ha='center', va='center', fontsize=14)
            ax.set_title(title)
            return
        
        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3, edge_color='gray', width=1)
        
        # Draw nodes
        entity_nodes = [n for n in G.nodes() if G.nodes[n]['node_type'] == 'entity']
        doc_nodes = [n for n in G.nodes() if G.nodes[n]['node_type'] == 'document']
        
        # Entity node colors based on importance
        if entity_nodes:
            entity_colors = []
            entity_sizes = []
            for n in entity_nodes:
                imp = G.nodes[n]['importance']
                # Normalize importance to [0, 1]
                if max_imp > min_imp:
                    norm_imp = (imp - min_imp) / (max_imp - min_imp)
                else:
                    norm_imp = 0.5
                entity_colors.append(cmap(norm_imp))
                entity_sizes.append(800 + 1500 * norm_imp)  # Size based on importance
            
            nx.draw_networkx_nodes(G, pos, nodelist=entity_nodes, 
                                  node_color=entity_colors, node_size=entity_sizes,
                                  ax=ax, alpha=0.9)
            
            # Add border for minimal nodes
            if highlight_minimal:
                minimal_entities = [n for n in entity_nodes if G.nodes[n]['is_minimal']]
                if minimal_entities:
                    minimal_sizes = [800 + 1500 * ((G.nodes[n]['importance'] - min_imp) / (max_imp - min_imp) if max_imp > min_imp else 0.5) 
                                    for n in minimal_entities]
                    nx.draw_networkx_nodes(G, pos, nodelist=minimal_entities,
                                          node_color='none', node_size=minimal_sizes,
                                          edgecolors='blue', linewidths=3,
                                          ax=ax)
        
        # Document node
        if doc_nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=doc_nodes,
                                  node_color='lightblue', node_size=1200,
                                  node_shape='s', ax=ax)
        
        # Labels - truncate long names
        labels = {}
        for n in G.nodes():
            label = G.nodes[n]['label']
            if len(label) > 20:
                label = label[:17] + "..."
            labels[n] = label
        
        nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')
    
    # Left: Full hypergraph
    draw_hypergraph(axes[0], 
                   f"Full Hypergraph ({num_total} entities)\nClassification maintained",
                   show_all=True, highlight_minimal=True)
    
    # Right: Minimal subgraph
    draw_hypergraph(axes[1],
                   f"Minimal Subgraph ({minimal_result['num_minimal']} entities, {compression*100:.1f}% compression)\nP(conspiracy)={final_prob:.3f}",
                   show_all=False, highlight_minimal=False)
    
    # Add text annotation with sample info
    label_str = "CONSPIRACY" if true_label == 1 else "CRITICAL"
    text_truncated = text[:100] + "..." if len(text) > 100 else text
    fig.suptitle(f"Sample {sample_idx}: {label_str}\n\"{text_truncated}\"", 
                fontsize=12, y=0.98)
    
    # Add colorbar for importance
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min_imp, vmax=max_imp))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', fraction=0.05, pad=0.08)
    cbar.set_label('Node Importance (LOO effect)', fontsize=10)
    
    # Add legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='High importance'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='Low importance'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markeredgecolor='blue', 
               markersize=10, markeredgewidth=2, label='Minimal subgraph node'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='lightblue', markersize=10, label='Document node'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9)
    
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


@torch.no_grad()
def generate_visualizations(cefg_model, test_dataset, output_dir='visualizations', 
                            sample_ratio=0.1, max_samples=50):
    """
    Generate visualizations for a subset of the test set.
    
    Args:
        cefg_model: The cefg model
        test_dataset: Test dataset
        output_dir: Directory to save visualizations
        sample_ratio: Fraction of test set to visualize (default 3%)
        max_samples: Maximum number of samples to visualize
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Sample indices
    num_samples = min(int(len(test_dataset) * sample_ratio), max_samples)
    sample_indices = random.sample(range(len(test_dataset)), num_samples)
    
    print(f"\n{'='*60}")
    print(f"Generating visualizations for {num_samples} samples ({sample_ratio*100:.1f}% of test set)")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")
    
    stats = {
        'total': num_samples,
        'successful': 0,
        'compressions': [],
        'by_label': {0: [], 1: []}  # compression by label
    }
    
    for idx, sample_idx in enumerate(tqdm(sample_indices, desc="Generating visualizations")):
        text, label = test_dataset[sample_idx]
        true_label = label.item() if hasattr(label, 'item') else label
        
        try:
            # Get hypergraph info
            ret = cefg_model([text])
            y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
            
            entity_features = batched_hypergraphs['entity'].x
            num_entities = entity_features.size(0)
            
            if num_entities < 2:
                continue
            
            # Get entity names
            entity_texts = entities_info.get('candidate_spans', [[]])[0]
            entity_names = [' '.join(entity_texts[i]) if i < len(entity_texts) else f"Entity_{i}" 
                          for i in range(num_entities)]
            
            # Compute importance scores (LOO)
            baseline_logits, _ = cefg_model.hyper_graph_classifier(
                x_dict=batched_hypergraphs.x_dict,
                edge_index_dict=batched_hypergraphs.edge_index_dict,
                batch_dict=batched_hypergraphs.batch_dict
            )
            baseline_prob = torch.sigmoid(baseline_logits).item()
            
            importance_scores = []
            for i in range(num_entities):
                masked_features = entity_features.clone()
                masked_features[i] = 0.0
                masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
                masked_x_dict['entity'] = masked_features
                
                masked_logits, _ = cefg_model.hyper_graph_classifier(
                    x_dict=masked_x_dict,
                    edge_index_dict=batched_hypergraphs.edge_index_dict,
                    batch_dict=batched_hypergraphs.batch_dict
                )
                masked_prob = torch.sigmoid(masked_logits).item()
                importance = abs(baseline_prob - masked_prob)
                importance_scores.append((i, importance, entity_names[i]))
            
            importance_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Find minimal subgraph (quietly)
            import sys
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            
            minimal_result = find_minimal_subgraph(cefg_model, text, true_label, strategy='greedy_add')
            
            sys.stdout = old_stdout
            
            if 'error' in minimal_result:
                continue
            
            # Generate visualization
            label_str = "conspiracy" if true_label == 1 else "critical"
            save_path = os.path.join(output_dir, f"sample_{idx:03d}_{label_str}.png")
            
            visualize_hypergraph_comparison(
                cefg_model, text, true_label, minimal_result,
                importance_scores, save_path=save_path, sample_idx=idx
            )
            
            stats['successful'] += 1
            stats['compressions'].append(minimal_result['compression'])
            stats['by_label'][true_label].append(minimal_result['compression'])
            
        except Exception as e:
            print(f"Error processing sample {sample_idx}: {e}")
            continue
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print("Visualization Summary")
    print(f"{'='*60}")
    print(f"Successfully generated: {stats['successful']}/{stats['total']} visualizations")
    
    if stats['compressions']:
        compressions = np.array(stats['compressions'])
        print(f"\nCompression Statistics (across all samples):")
        print(f"  Mean compression: {compressions.mean()*100:.1f}%")
        print(f"  Std compression:  {compressions.std()*100:.1f}%")
        print(f"  Min compression:  {compressions.min()*100:.1f}%")
        print(f"  Max compression:  {compressions.max()*100:.1f}%")
        
        if stats['by_label'][0]:
            print(f"\nCRITICAL samples: mean compression = {np.mean(stats['by_label'][0])*100:.1f}%")
        if stats['by_label'][1]:
            print(f"CONSPIRACY samples: mean compression = {np.mean(stats['by_label'][1])*100:.1f}%")
    
    # Generate summary histogram
    if stats['compressions']:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(np.array(stats['compressions']) * 100, bins=20, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(stats['compressions']) * 100, color='red', linestyle='--', 
                  label=f'Mean: {np.mean(stats["compressions"])*100:.1f}%')
        ax.set_xlabel('Compression (%)', fontsize=12)
        ax.set_ylabel('Number of Samples', fontsize=12)
        ax.set_title('Distribution of Subgraph Compression Rates', fontsize=14)
        ax.legend()
        
        summary_path = os.path.join(output_dir, 'compression_summary.png')
        plt.savefig(summary_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSummary histogram saved to: {summary_path}")
    
    return stats


def visualize_hyperedge_graph(cefg_model, text, true_label, minimal_result,
                               save_path=None, sample_idx=0):
    """
    Visualize hypergraph with hyperedges as the focus (bipartite graph visualization).
    
    Shows entities connected to hyperedges, with hyperedge importance coloring.
    """
    fig, axes = plt.subplots(1, 2, figsize=(22, 12))
    
    # Get data
    importance_scores = minimal_result.get('importance_scores', [])
    minimal_hyperedges = set(h['hyperedge_idx'] for h in minimal_result.get('minimal_hyperedges', []))
    num_total = minimal_result['num_total']
    compression = minimal_result['compression']
    final_prob = minimal_result['final_prob']
    
    # Get cefg output for entity names
    ret = cefg_model([text])
    _, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
    
    entity_texts = entities_info.get('candidate_spans', [[]])[0]
    num_entities = batched_hypergraphs['entity'].x.size(0)
    entity_names = [' '.join(entity_texts[i])[:20] if i < len(entity_texts) else f"E{i}" 
                   for i in range(num_entities)]
    
    # Get edge connections
    edge_key = ('entity', 'incidence', 'hyperedge')
    if edge_key in batched_hypergraphs.edge_index_dict:
        edge_index = batched_hypergraphs.edge_index_dict[edge_key]
        entity_indices = edge_index[0].tolist()
        hyperedge_indices = edge_index[1].tolist()
    else:
        entity_indices, hyperedge_indices = [], []
    
    # Normalize importance for color mapping
    if importance_scores:
        max_imp = max(imp for _, imp, _ in importance_scores)
        min_imp = min(imp for _, imp, _ in importance_scores)
    else:
        max_imp, min_imp = 1, 0
    
    cmap = plt.cm.RdYlGn_r
    
    def draw_bipartite(ax, title, show_all_hyperedges=True):
        """Draw bipartite graph: entities <-> hyperedges"""
        G = nx.Graph()
        
        # Add entity nodes (left side)
        for i, name in enumerate(entity_names):
            G.add_node(f"E{i}", label=name, bipartite=0, node_type='entity')
        
        # Add hyperedge nodes (right side)
        for h_idx, imp, _ in importance_scores:
            is_minimal = h_idx in minimal_hyperedges
            if show_all_hyperedges or is_minimal:
                G.add_node(f"H{h_idx}", label=f"HE{h_idx}", bipartite=1, 
                          node_type='hyperedge', importance=imp, is_minimal=is_minimal)
        
        # Add edges between entities and hyperedges
        for e_idx, h_idx in zip(entity_indices, hyperedge_indices):
            is_minimal = h_idx in minimal_hyperedges
            if show_all_hyperedges or is_minimal:
                if f"E{e_idx}" in G.nodes() and f"H{h_idx}" in G.nodes():
                    G.add_edge(f"E{e_idx}", f"H{h_idx}")
        
        if len(G.nodes()) == 0:
            ax.text(0.5, 0.5, "No data", ha='center', va='center', fontsize=14)
            ax.set_title(title)
            return
        
        # Bipartite layout
        entity_nodes = [n for n in G.nodes() if G.nodes[n].get('node_type') == 'entity']
        hyperedge_nodes = [n for n in G.nodes() if G.nodes[n].get('node_type') == 'hyperedge']
        
        pos = {}
        # Entities on left
        for i, n in enumerate(entity_nodes):
            pos[n] = (-1, 1 - 2*i/(max(len(entity_nodes)-1, 1)))
        # Hyperedges on right
        for i, n in enumerate(hyperedge_nodes):
            pos[n] = (1, 1 - 2*i/(max(len(hyperedge_nodes)-1, 1)))
        
        # Draw edges first
        edge_colors = []
        for u, v in G.edges():
            h_node = v if v.startswith('H') else u
            h_idx = int(h_node[1:])
            is_minimal = h_idx in minimal_hyperedges
            edge_colors.append('blue' if is_minimal else 'lightgray')
        
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.5, edge_color=edge_colors, width=1.5)
        
        # Draw entity nodes (circles, light gray)
        if entity_nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=entity_nodes,
                                  node_color='lightgray', node_size=600,
                                  node_shape='o', ax=ax, alpha=0.8)
        
        # Draw hyperedge nodes (squares, colored by importance)
        if hyperedge_nodes:
            he_colors = []
            he_sizes = []
            for n in hyperedge_nodes:
                imp = G.nodes[n].get('importance', 0)
                if max_imp > min_imp:
                    norm_imp = (imp - min_imp) / (max_imp - min_imp)
                else:
                    norm_imp = 0.5
                he_colors.append(cmap(norm_imp))
                he_sizes.append(800 + 1200 * norm_imp)
            
            nx.draw_networkx_nodes(G, pos, nodelist=hyperedge_nodes,
                                  node_color=he_colors, node_size=he_sizes,
                                  node_shape='s', ax=ax, alpha=0.9)
            
            # Blue border for minimal hyperedges
            minimal_he = [n for n in hyperedge_nodes if G.nodes[n].get('is_minimal', False)]
            if minimal_he:
                minimal_sizes = [800 + 1200 * ((G.nodes[n]['importance'] - min_imp) / (max_imp - min_imp) 
                                if max_imp > min_imp else 0.5) for n in minimal_he]
                nx.draw_networkx_nodes(G, pos, nodelist=minimal_he,
                                      node_color='none', node_size=minimal_sizes,
                                      node_shape='s', edgecolors='blue', linewidths=3, ax=ax)
        
        # Labels
        labels = {n: G.nodes[n]['label'][:15] for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=7, ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')
    
    # Left: Full hypergraph
    draw_bipartite(axes[0], f"Full Hypergraph\n({num_entities} entities, {num_total} hyperedges)")
    
    # Right: Minimal hyperedges only
    draw_bipartite(axes[1], f"Minimal Hyperedges\n({minimal_result['num_minimal']} hyperedges, {compression*100:.1f}% compression)\nP(conspiracy)={final_prob:.3f}",
                  show_all_hyperedges=False)
    
    # Title
    label_str = "CONSPIRACY" if true_label == 1 else "CRITICAL"
    text_truncated = text[:100] + "..." if len(text) > 100 else text
    fig.suptitle(f"Sample {sample_idx}: {label_str}\n\"{text_truncated}\"", fontsize=12, y=0.98)
    
    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min_imp, vmax=max_imp))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', fraction=0.05, pad=0.08)
    cbar.set_label('Hyperedge Importance (LOO effect)', fontsize=10)
    
    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgray', markersize=10, label='Entity'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='red', markersize=10, label='High importance HE'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='green', markersize=10, label='Low importance HE'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='none', markeredgecolor='blue',
               markersize=10, markeredgewidth=2, label='Minimal hyperedge'),
        Line2D([0], [0], color='blue', linewidth=2, label='Minimal edge'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=9)
    
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


@torch.no_grad()
def generate_hyperedge_visualizations(cefg_model, test_dataset, output_dir='visualizations/hyperedge',
                                       sample_ratio=0.03, max_samples=50):
    """
    Generate hyperedge-focused visualizations for a subset of the test set.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    num_samples = min(int(len(test_dataset) * sample_ratio), max_samples)
    sample_indices = random.sample(range(len(test_dataset)), num_samples)
    
    print(f"\n{'='*60}")
    print(f"Generating HYPEREDGE visualizations for {num_samples} samples")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")
    
    stats = {
        'total': num_samples,
        'successful': 0,
        'compressions': [],
        'by_label': {0: [], 1: []}
    }
    
    for idx, sample_idx in enumerate(tqdm(sample_indices, desc="Generating hyperedge visualizations")):
        text, label = test_dataset[sample_idx]
        true_label = label.item() if hasattr(label, 'item') else label
        
        try:
            # Suppress output during minimal hyperedge finding
            import sys
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            
            minimal_result = find_minimal_hyperedges(cefg_model, text, true_label, strategy='greedy_add')
            
            sys.stdout = old_stdout
            
            if 'error' in minimal_result:
                continue
            
            # Generate visualization
            label_str = "conspiracy" if true_label == 1 else "critical"
            save_path = os.path.join(output_dir, f"sample_{idx:03d}_{label_str}.png")
            
            visualize_hyperedge_graph(cefg_model, text, true_label, minimal_result,
                                      save_path=save_path, sample_idx=idx)
            
            stats['successful'] += 1
            stats['compressions'].append(minimal_result['compression'])
            stats['by_label'][true_label].append(minimal_result['compression'])
            
        except Exception as e:
            print(f"Error processing sample {sample_idx}: {e}")
            continue
    
    # Summary
    print(f"\n{'='*60}")
    print("Hyperedge Visualization Summary")
    print(f"{'='*60}")
    print(f"Successfully generated: {stats['successful']}/{stats['total']} visualizations")
    
    if stats['compressions']:
        compressions = np.array(stats['compressions'])
        print(f"\nHyperedge Compression Statistics:")
        print(f"  Mean: {compressions.mean()*100:.1f}%")
        print(f"  Std:  {compressions.std()*100:.1f}%")
        print(f"  Min:  {compressions.min()*100:.1f}%")
        print(f"  Max:  {compressions.max()*100:.1f}%")
        
        # Histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(compressions * 100, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(compressions.mean() * 100, color='red', linestyle='--',
                  label=f'Mean: {compressions.mean()*100:.1f}%')
        ax.set_xlabel('Hyperedge Compression (%)', fontsize=12)
        ax.set_ylabel('Number of Samples', fontsize=12)
        ax.set_title('Distribution of Hyperedge Compression Rates', fontsize=14)
        ax.legend()
        
        summary_path = os.path.join(output_dir, 'hyperedge_compression_summary.png')
        plt.savefig(summary_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSummary saved to: {summary_path}")
    
    return stats


# ============================================================================
# Experiment: Post-BERT Entity Masking (Before Enricher/GNN)
# ============================================================================

@torch.no_grad()
def experiment_post_bert_masking(cefg_model, test_dataset, sample_ratio=0.1, max_samples=200):
    """
    Compute causal effects by masking entity embeddings AFTER BERT but BEFORE Enricher.
    
    This tests: "If we zero out an entity embedding after BERT extracted it,
    but before the Enricher (self-attention) and GNN see it, does classification change?"
    
    Architecture:
        Text → BERT → Entity Embeddings → [MASK HERE] → Enricher → GNN → Classification
    
    Compare this to:
        - Node-masking (after GNN): ITE std ~0.005 (88% need ≤1 node)
        - Text removal (before BERT): Tests if BERT already spillover
    
    This experiment isolates: Does Enricher + GNN cause spillover?
    """
    cefg_model.eval()
    
    num_samples = min(int(len(test_dataset) * sample_ratio), max_samples)
    sample_indices = random.sample(range(len(test_dataset)), num_samples)
    
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: Post-BERT Entity Masking")
    print(f"{'='*70}")
    print(f"Testing {num_samples} samples")
    print(f"Masking entity embeddings AFTER BERT, BEFORE Enricher/GNN")
    
    all_ites = []
    results = {
        'samples': [],
        'total_entities': 0,
        'classification_flipped': 0,
        'empty_correct': 0,
        'one_entity_correct': 0,
        'entities_needed': [],
    }
    
    for idx, sample_idx in enumerate(tqdm(sample_indices, desc="Post-BERT masking")):
        text, label = test_dataset[sample_idx]
        true_label = label.item() if hasattr(label, 'item') else label
        
        try:
            # Step 1: Baseline (no masking)
            ret = cefg_model([text])
            y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
            
            baseline_prob = torch.sigmoid(y_clf).item()
            baseline_pred = 1 if baseline_prob > 0.5 else 0
            
            candidate_spans = entities_info.get('candidate_spans', [[]])[0]
            num_entities = len(candidate_spans)
            
            if num_entities == 0:
                continue
            
            results['total_entities'] += num_entities
            
            # Step 2: For each entity, mask it post-BERT and measure effect
            entity_ites = []
            
            for ent_idx in range(num_entities):
                # Mask this single entity
                y_masked, _, _ = cefg_model.forward_with_entity_mask(
                    [text], 
                    entity_mask=[[ent_idx]]
                )
                masked_prob = torch.sigmoid(y_masked).item()
                
                # ITE = baseline - masked (positive means entity supports the prediction)
                ite = baseline_prob - masked_prob
                entity_ites.append(ite)
                all_ites.append(ite)
                
                # Check if flipped
                masked_pred = 1 if masked_prob > 0.5 else 0
                if baseline_pred != masked_pred:
                    results['classification_flipped'] += 1
            
            # Step 3: Find minimal entities using greedy-add
            # Sort by |ITE| (most important first)
            importance_order = sorted(range(num_entities), key=lambda i: abs(entity_ites[i]), reverse=True)
            
            # Start with all masked, add one by one
            entities_needed = num_entities  # Default: need all
            
            for n_entities in range(num_entities + 1):
                if n_entities == 0:
                    mask_all = list(range(num_entities))
                else:
                    # Keep top n_entities, mask the rest
                    keep = set(importance_order[:n_entities])
                    mask_all = [i for i in range(num_entities) if i not in keep]
                
                y_partial, _, _ = cefg_model.forward_with_entity_mask(
                    [text],
                    entity_mask=[mask_all]
                )
                partial_prob = torch.sigmoid(y_partial).item()
                partial_pred = 1 if partial_prob > 0.5 else 0
                
                if partial_pred == true_label:
                    entities_needed = n_entities
                    break
            
            results['entities_needed'].append(entities_needed)
            
            if entities_needed == 0:
                results['empty_correct'] += 1
            elif entities_needed == 1:
                results['one_entity_correct'] += 1
            
            results['samples'].append({
                'sample_idx': sample_idx,
                'true_label': true_label,
                'num_entities': num_entities,
                'entities_needed': entities_needed,
                'baseline_prob': baseline_prob,
                'ite_mean': np.mean(entity_ites),
                'ite_std': np.std(entity_ites),
                'ite_max': np.max(np.abs(entity_ites)),
            })
            
        except Exception as e:
            print(f"Error on sample {sample_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # ========== PRINT RESULTS ==========
    all_ites = np.array(all_ites)
    total_valid = len(results['entities_needed'])
    
    print(f"\n{'='*70}")
    print("RESULTS: Post-BERT Entity Masking")
    print(f"{'='*70}")
    
    print(f"\nTotal samples analyzed: {total_valid}")
    print(f"Total entities analyzed: {results['total_entities']}")
    
    print(f"\n--- ITE Distribution (Post-BERT Masking) ---")
    print(f"Mean ITE:     {all_ites.mean():.4f}")
    print(f"Std ITE:      {all_ites.std():.4f}")
    print(f"Min ITE:      {all_ites.min():.4f}")
    print(f"Max ITE:      {all_ites.max():.4f}")
    print(f"Mean |ITE|:   {np.mean(np.abs(all_ites)):.4f}")
    
    print(f"\nClassifications FLIPPED: {results['classification_flipped']}/{results['total_entities']} ({100*results['classification_flipped']/max(1,results['total_entities']):.1f}%)")
    
    # Minimal entities distribution
    entities_needed = np.array(results['entities_needed'])
    
    print(f"\n--- Minimal Entities Needed (Post-BERT) ---")
    print(f"Mean: {entities_needed.mean():.2f}")
    print(f"Median: {np.median(entities_needed):.0f}")
    print(f"Correct with 0 entities: {results['empty_correct']}/{total_valid} ({100*results['empty_correct']/total_valid:.1f}%)")
    print(f"Correct with 1 entity:   {results['one_entity_correct']}/{total_valid} ({100*results['one_entity_correct']/total_valid:.1f}%)")
    print(f"Correct with ≤1 entity:  {results['empty_correct']+results['one_entity_correct']}/{total_valid} ({100*(results['empty_correct']+results['one_entity_correct'])/total_valid:.1f}%)")
    
    # Histogram
    print(f"\n--- Histogram ---")
    max_n = min(10, int(entities_needed.max()) + 1) if len(entities_needed) > 0 else 10
    for n in range(max_n + 1):
        count = np.sum(entities_needed == n)
        pct = 100 * count / total_valid if total_valid > 0 else 0
        bar = '█' * int(pct / 2)
        print(f"  {n:2d} entities: {count:4d} ({pct:5.1f}%) {bar}")
    
    # Comparison
    print(f"\n{'='*70}")
    print("COMPARISON")
    print(f"{'='*70}")
    print(f"Post-GNN masking:    88% need ≤1 node  (ITE std ~0.005)")
    print(f"Post-BERT masking:   {100*(results['empty_correct']+results['one_entity_correct'])/total_valid:.1f}% need ≤1 entity (ITE std {all_ites.std():.4f})")
    
    if all_ites.std() < 0.01:
        print(f"\n→ Similar to post-GNN! The spillover is from BERT, not Enricher/GNN.")
    else:
        print(f"\n→ Larger effects! Enricher/GNN DOES contribute to spillover.")
    print(f"{'='*70}\n")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    ax = axes[0]
    ax.hist(all_ites, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(0, color='black', linestyle='-', linewidth=1)
    ax.axvline(all_ites.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {all_ites.mean():.3f}')
    ax.set_xlabel('ITE (Post-BERT Masking)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('ITE Distribution (Mask After BERT, Before Enricher)', fontsize=11)
    ax.legend()
    
    ax = axes[1]
    bins = np.arange(0, min(15, entities_needed.max() + 2)) - 0.5
    ax.hist(entities_needed, bins=bins, edgecolor='black', alpha=0.7, color='coral')
    ax.axvline(entities_needed.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {entities_needed.mean():.1f}')
    ax.set_xlabel('Entities Needed', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Minimal Entities for Correct Classification', fontsize=11)
    ax.legend()
    
    ax = axes[2]
    # Compare to post-GNN (reference line)
    ax.bar(['Post-GNN\n(previous)', 'Post-BERT\n(this exp)'], 
           [88, 100*(results['empty_correct']+results['one_entity_correct'])/total_valid],
           color=['lightgray', 'steelblue'], edgecolor='black')
    ax.set_ylabel('% Correct with ≤1 Entity', fontsize=12)
    ax.set_title('Comparison: Where is Spillover?', fontsize=11)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    os.makedirs('visualizations', exist_ok=True)
    save_path = 'visualizations/experiment_post_bert_masking.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n✓ Visualization saved to: {save_path}")
    
    return results


# ============================================================================
# Experiment: TRUE Causal Effects (Text-Level Intervention)
# ============================================================================

@torch.no_grad()
def experiment_true_causal_effects(cefg_model, test_dataset, sample_ratio=0.1, max_samples=100):
    """
    Compute TRUE causal effects by removing entities FROM THE TEXT before BERT.
    
    Unlike node masking (which is too late - BERT already distributed the info),
    this removes the entity from the raw text and re-runs the full pipeline.
    
    For each sample:
    1. Get baseline classification with full text
    2. For each entity span in the text:
       - Remove that span from the text (or replace with [MASK])
       - Re-run full cefg pipeline
       - Compute ITE = baseline_prob - modified_prob
    """
    cefg_model.eval()
    
    num_samples = min(int(len(test_dataset) * sample_ratio), max_samples)
    sample_indices = random.sample(range(len(test_dataset)), num_samples)
    
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: TRUE Causal Effects (Text-Level Intervention)")
    print(f"{'='*70}")
    print(f"Testing {num_samples} samples")
    print(f"This removes entities from RAW TEXT before BERT processing.")
    
    all_ites = []
    all_ites_abs = []
    results = {
        'samples': [],
        'all_ites': [],
        'classification_flipped': 0,
        'total_entities': 0,
    }
    
    for idx, sample_idx in enumerate(tqdm(sample_indices, desc="Computing TRUE causal effects")):
        text, label = test_dataset[sample_idx]
        true_label = label.item() if hasattr(label, 'item') else label
        
        try:
            # Step 1: Get baseline with full text
            ret = cefg_model([text])
            y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
            
            baseline_prob = torch.sigmoid(y_clf).item()
            baseline_pred = 1 if baseline_prob > 0.5 else 0
            
            # Get entity information
            candidate_spans = entities_info.get('candidate_spans', [[]])[0]  # List of token lists
            candidate_pos = entities_info.get('candidate_pos', [[]])[0]      # List of (start, end) tuples
            
            num_entities = len(candidate_spans)
            if num_entities == 0:
                continue
            
            results['total_entities'] += num_entities
            
            # Step 2: For each entity, remove from text and re-classify
            sample_ites = []
            entity_results = []
            
            for ent_idx, (span_tokens, (start_pos, end_pos)) in enumerate(zip(candidate_spans, candidate_pos)):
                entity_text = ' '.join(span_tokens)
                
                # Remove entity from text by replacing with empty or [MASK]
                # We need to work with the original text, not tokens
                # Strategy: Find the entity text in the original and remove it
                modified_text = _remove_entity_from_text(text, entity_text)
                
                if modified_text == text:
                    # Entity not found in text (tokenization mismatch), skip
                    continue
                
                # Re-run full pipeline on modified text
                try:
                    ret_modified = cefg_model([modified_text])
                    y_modified, _, _, _, _, _, _, _ = ret_modified
                    modified_prob = torch.sigmoid(y_modified).item()
                except:
                    # Pipeline failed (e.g., no entities found)
                    modified_prob = 0.5  # Default to uncertain
                
                # Compute ITE
                ite = baseline_prob - modified_prob  # Positive = entity supports conspiracy
                sample_ites.append(ite)
                all_ites.append(ite)
                all_ites_abs.append(abs(ite))
                
                # Check if classification flipped
                modified_pred = 1 if modified_prob > 0.5 else 0
                flipped = baseline_pred != modified_pred
                if flipped:
                    results['classification_flipped'] += 1
                
                entity_results.append({
                    'entity': entity_text,
                    'ite': ite,
                    'baseline_prob': baseline_prob,
                    'modified_prob': modified_prob,
                    'flipped': flipped,
                })
            
            results['samples'].append({
                'sample_idx': sample_idx,
                'true_label': true_label,
                'baseline_prob': baseline_prob,
                'baseline_correct': baseline_pred == true_label,
                'num_entities': num_entities,
                'entities': entity_results,
                'ite_mean': np.mean(sample_ites) if sample_ites else 0,
                'ite_std': np.std(sample_ites) if sample_ites else 0,
                'ite_max': np.max(np.abs(sample_ites)) if sample_ites else 0,
            })
            
        except Exception as e:
            print(f"Error on sample {sample_idx}: {e}")
            continue
    
    # ========== PRINT RESULTS ==========
    all_ites = np.array(all_ites)
    all_ites_abs = np.array(all_ites_abs)
    
    print(f"\n{'='*70}")
    print("RESULTS: TRUE Causal Effects")
    print(f"{'='*70}")
    
    print(f"\nTotal samples analyzed: {len(results['samples'])}")
    print(f"Total entities analyzed: {results['total_entities']}")
    print(f"Classifications that FLIPPED: {results['classification_flipped']}/{results['total_entities']} ({100*results['classification_flipped']/max(1,results['total_entities']):.1f}%)")
    
    print(f"\n--- ITE Distribution (Text-Level Intervention) ---")
    print(f"Mean ITE:     {all_ites.mean():.4f}")
    print(f"Std ITE:      {all_ites.std():.4f}")
    print(f"Min ITE:      {all_ites.min():.4f}")
    print(f"Max ITE:      {all_ites.max():.4f}")
    print(f"Mean |ITE|:   {all_ites_abs.mean():.4f}")
    
    # Compare to node-masking ITEs (which were ~0.005)
    print(f"\n--- Comparison ---")
    print(f"Node-masking ITE std:     ~0.005 (from previous experiment)")
    print(f"Text-removal ITE std:     {all_ites.std():.4f}")
    print(f"Ratio:                    {all_ites.std()/0.005:.1f}x larger (if >1, text-level matters more)")
    
    # Histogram of |ITE|
    print(f"\n--- |ITE| Histogram ---")
    thresholds = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    for t in thresholds:
        count = np.sum(all_ites_abs > t)
        pct = 100 * count / len(all_ites_abs)
        bar = '█' * int(pct / 2)
        print(f"  |ITE| > {t:.2f}: {count:4d} ({pct:5.1f}%) {bar}")
    
    # ========== VISUALIZATIONS ==========
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. ITE distribution
    ax = axes[0]
    ax.hist(all_ites, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(0, color='black', linestyle='-', linewidth=1)
    ax.axvline(all_ites.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {all_ites.mean():.3f}')
    ax.set_xlabel('ITE (Causal Effect)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('TRUE Causal Effects (Text-Level Removal)', fontsize=12)
    ax.legend()
    
    # 2. |ITE| distribution
    ax = axes[1]
    ax.hist(all_ites_abs, bins=50, edgecolor='black', alpha=0.7, color='coral')
    ax.axvline(all_ites_abs.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {all_ites_abs.mean():.3f}')
    ax.axvline(0.5, color='green', linestyle=':', linewidth=2, label='Flip threshold (0.5)')
    ax.set_xlabel('|ITE| (Absolute Causal Effect)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Distribution of Absolute Effects', fontsize=12)
    ax.legend()
    
    # 3. Per-sample max |ITE|
    ax = axes[2]
    max_ites = [s['ite_max'] for s in results['samples']]
    ax.hist(max_ites, bins=30, edgecolor='black', alpha=0.7, color='mediumseagreen')
    ax.axvline(np.mean(max_ites), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(max_ites):.3f}')
    ax.set_xlabel('Max |ITE| per Sample', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Most Important Entity per Sample', fontsize=12)
    ax.legend()
    
    plt.tight_layout()
    
    os.makedirs('visualizations', exist_ok=True)
    save_path = 'visualizations/experiment_true_causal_effects.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n✓ Visualization saved to: {save_path}")
    
    # ========== KEY FINDING ==========
    print(f"\n{'='*70}")
    print("KEY FINDING")
    print(f"{'='*70}")
    if all_ites.std() > 0.02:
        print(f"★ Text-level removal shows SIGNIFICANT causal effects (std={all_ites.std():.3f})")
        print(f"  This confirms: BERT causes spillover, not message passing!")
        print(f"  {results['classification_flipped']} entities caused classification to FLIP when removed.")
    else:
        print(f"★ Text-level removal shows SMALL effects (std={all_ites.std():.3f})")
        print(f"  Even removing from raw text doesn't change much.")
        print(f"  The model may be using document-level features, not entities.")
    print(f"{'='*70}\n")
    
    return results


def _remove_entity_from_text(text: str, entity: str) -> str:
    """
    Remove an entity from text. Handles common tokenization mismatches.
    
    Returns modified text, or original text if entity not found.
    """
    # Direct match
    if entity in text:
        return text.replace(entity, '', 1).strip()
    
    # Try without ## artifacts from BERT tokenization
    entity_clean = entity.replace(' ##', '').replace('##', '')
    if entity_clean in text:
        return text.replace(entity_clean, '', 1).strip()
    
    # Try case-insensitive
    import re
    pattern = re.escape(entity_clean)
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return text[:match.start()] + text[match.end():].strip()
    
    # Entity not found - return original
    return text


# ============================================================================
# Experiment: Minimal Nodes with TRUE Causal (Text-Level)
# ============================================================================

@torch.no_grad()
def experiment_minimal_nodes_true_causal(cefg_model, test_dataset, sample_ratio=0.05, max_samples=50):
    """
    Like experiment_minimal_nodes_needed, but uses TEXT-LEVEL removal.
    
    For each sample:
    1. Compute TRUE causal effect of each entity (text removal)
    2. Sort entities by |ITE|
    3. Remove entities one by one (least important first) until classification flips
    
    This tells us: How many entities TRULY matter when we intervene properly?
    """
    cefg_model.eval()
    
    num_samples = min(int(len(test_dataset) * sample_ratio), max_samples)
    sample_indices = random.sample(range(len(test_dataset)), num_samples)
    
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: Minimal Entities Needed (TRUE Text-Level Intervention)")
    print(f"{'='*70}")
    print(f"Testing {num_samples} samples (this is SLOW - full re-inference per removal)")
    
    results = {
        'entities_needed': [],
        'total_entities': [],
        'fraction_needed': [],
        'empty_correct': 0,
        'one_entity_correct': 0,
        'all_entities_needed': 0,
        'baseline_wrong': 0,
    }
    
    for idx, sample_idx in enumerate(tqdm(sample_indices, desc="Testing TRUE minimal entities")):
        text, label = test_dataset[sample_idx]
        true_label = label.item() if hasattr(label, 'item') else label
        
        try:
            # Baseline
            ret = cefg_model([text])
            y_clf, entities_info, _, _, _, _, _, _ = ret
            
            baseline_prob = torch.sigmoid(y_clf).item()
            baseline_pred = 1 if baseline_prob > 0.5 else 0
            
            if baseline_pred != true_label:
                results['baseline_wrong'] += 1
                continue  # Skip samples where baseline is already wrong
            
            candidate_spans = entities_info.get('candidate_spans', [[]])[0]
            num_entities = len(candidate_spans)
            
            if num_entities == 0:
                continue
            
            # Compute TRUE ITEs for all entities
            entity_ites = []
            for span_tokens in candidate_spans:
                entity_text = ' '.join(span_tokens)
                modified_text = _remove_entity_from_text(text, entity_text)
                
                if modified_text == text:
                    entity_ites.append((entity_text, 0))  # Can't remove, assume no effect
                    continue
                
                try:
                    ret_mod = cefg_model([modified_text])
                    y_mod, _, _, _, _, _, _, _ = ret_mod
                    mod_prob = torch.sigmoid(y_mod).item()
                    ite = abs(baseline_prob - mod_prob)
                except:
                    ite = 0
                
                entity_ites.append((entity_text, ite))
            
            # Sort by importance (descending)
            entity_ites.sort(key=lambda x: x[1], reverse=True)
            
            # Now test: starting with MOST important, how many do we need?
            # (Greedy add by importance)
            current_text = text
            entities_added = 0
            
            # Actually, let's do greedy-remove from least important
            # Start with full text, remove least important until classification flips
            removed_entities = []
            current_text = text
            
            for entity_text, ite in reversed(entity_ites):  # Least important first
                modified_text = _remove_entity_from_text(current_text, entity_text)
                if modified_text == current_text:
                    continue  # Couldn't remove
                
                try:
                    ret_mod = cefg_model([modified_text])
                    y_mod, _, _, _, _, _, _, _ = ret_mod
                    mod_prob = torch.sigmoid(y_mod).item()
                    mod_pred = 1 if mod_prob > 0.5 else 0
                except:
                    mod_pred = baseline_pred  # Assume unchanged on error
                
                if mod_pred != true_label:
                    # Classification flipped! Previous state was minimal
                    break
                
                # Still correct, continue removing
                current_text = modified_text
                removed_entities.append(entity_text)
            
            entities_needed = num_entities - len(removed_entities)
            
            results['entities_needed'].append(entities_needed)
            results['total_entities'].append(num_entities)
            results['fraction_needed'].append(entities_needed / num_entities)
            
            if entities_needed == 0:
                results['empty_correct'] += 1
            elif entities_needed == 1:
                results['one_entity_correct'] += 1
            elif entities_needed == num_entities:
                results['all_entities_needed'] += 1
                
        except Exception as e:
            print(f"Error on sample {sample_idx}: {e}")
            continue
    
    # Print results
    total_valid = len(results['entities_needed'])
    if total_valid == 0:
        print("No valid samples!")
        return results
    
    entities_needed = np.array(results['entities_needed'])
    
    print(f"\n{'='*70}")
    print("RESULTS: TRUE Minimal Entities")
    print(f"{'='*70}")
    print(f"Total samples: {total_valid}")
    print(f"Baseline wrong (skipped): {results['baseline_wrong']}")
    
    print(f"\n--- Distribution ---")
    print(f"Mean entities needed: {entities_needed.mean():.2f}")
    print(f"Median: {np.median(entities_needed):.0f}")
    print(f"Std: {entities_needed.std():.2f}")
    
    print(f"\n--- Histogram ---")
    for n in range(min(10, int(entities_needed.max()) + 1)):
        count = np.sum(entities_needed == n)
        pct = 100 * count / total_valid
        bar = '█' * int(pct / 2)
        print(f"  {n:2d} entities: {count:4d} ({pct:5.1f}%) {bar}")
    
    print(f"\n  Empty correct (0): {results['empty_correct']} ({100*results['empty_correct']/total_valid:.1f}%)")
    print(f"  One entity:        {results['one_entity_correct']} ({100*results['one_entity_correct']/total_valid:.1f}%)")
    print(f"  ALL entities:      {results['all_entities_needed']} ({100*results['all_entities_needed']/total_valid:.1f}%)")
    
    # Key comparison
    print(f"\n{'='*70}")
    print("COMPARISON: Node-Masking vs Text-Removal")
    print(f"{'='*70}")
    print(f"Node-masking: 88% correct with ≤1 node (BERT spillover)")
    print(f"Text-removal: {100*(results['empty_correct']+results['one_entity_correct'])/total_valid:.1f}% correct with ≤1 entity")
    print(f"{'='*70}\n")
    
    return results


# ============================================================================
# Experiment: How many nodes are needed for correct classification?
# ============================================================================

@torch.no_grad()
def experiment_minimal_nodes_needed(cefg_model, test_dataset, sample_ratio=0.1, max_samples=200):
    """
    Experiment to determine how many nodes are typically needed for correct classification.
    
    For each sample:
    1. Start with empty graph (all nodes masked)
    2. Add nodes one by one (most important first)
    3. Record at which step classification becomes correct
    
    This tests the hypothesis: "Does a single node suffice?"
    
    Returns detailed statistics about minimal subgraph sizes.
    """
    cefg_model.eval()
    
    num_samples = min(int(len(test_dataset) * sample_ratio), max_samples)
    sample_indices = random.sample(range(len(test_dataset)), num_samples)
    
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: How many nodes are needed for correct classification?")
    print(f"{'='*70}")
    print(f"Testing {num_samples} samples ({sample_ratio*100:.1f}% of test set)")
    
    results = {
        'nodes_needed': [],           # Number of nodes needed for each sample
        'total_nodes': [],            # Total nodes in each sample
        'fraction_needed': [],        # Fraction of nodes needed
        'empty_correct': 0,           # Samples correct with 0 nodes (bias)
        'one_node_correct': 0,        # Samples correct with just 1 node
        'all_nodes_needed': 0,        # Samples that needed ALL nodes
        'never_correct': 0,           # Samples that never became correct (baseline was wrong)
        'baseline_wrong': 0,          # Samples where baseline (full graph) was wrong
        'by_label': {0: [], 1: []},   # nodes_needed by label
        'details': [],                # Detailed per-sample info
    }
    
    for idx, sample_idx in enumerate(tqdm(sample_indices, desc="Testing samples")):
        text, label = test_dataset[sample_idx]
        true_label = label.item() if hasattr(label, 'item') else label
        
        try:
            ret = cefg_model([text])
            y_clf, entities_info, batched_hypergraphs, _, _, _, _, _ = ret
            
            entity_features = batched_hypergraphs['entity'].x
            num_entities = entity_features.size(0)
            
            if num_entities == 0:
                continue
            
            # Get entity names
            entity_texts = entities_info.get('candidate_spans', [[]])[0]
            entity_names = [' '.join(entity_texts[i]) if i < len(entity_texts) else f"E{i}" 
                          for i in range(num_entities)]
            
            # Baseline probability (full graph)
            baseline_logits, _ = cefg_model.hyper_graph_classifier(
                x_dict=batched_hypergraphs.x_dict,
                edge_index_dict=batched_hypergraphs.edge_index_dict,
                batch_dict=batched_hypergraphs.batch_dict
            )
            baseline_prob = torch.sigmoid(baseline_logits).item()
            baseline_pred = 1 if baseline_prob > 0.5 else 0
            baseline_correct = baseline_pred == true_label
            
            # Track if baseline was wrong
            if not baseline_correct:
                results['baseline_wrong'] += 1
            
            # Compute importance scores (LOO)
            importance_scores = []
            for i in range(num_entities):
                masked_features = entity_features.clone()
                masked_features[i] = 0.0
                masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
                masked_x_dict['entity'] = masked_features
                
                masked_logits, _ = cefg_model.hyper_graph_classifier(
                    x_dict=masked_x_dict,
                    edge_index_dict=batched_hypergraphs.edge_index_dict,
                    batch_dict=batched_hypergraphs.batch_dict
                )
                masked_prob = torch.sigmoid(masked_logits).item()
                importance = abs(baseline_prob - masked_prob)
                importance_scores.append((i, importance, entity_names[i]))
            
            importance_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Start with empty graph
            masked_features = torch.zeros_like(entity_features)
            masked_x_dict = {k: v for k, v in batched_hypergraphs.x_dict.items()}
            masked_x_dict['entity'] = masked_features
            
            # Check empty graph
            logits, _ = cefg_model.hyper_graph_classifier(
                x_dict=masked_x_dict,
                edge_index_dict=batched_hypergraphs.edge_index_dict,
                batch_dict=batched_hypergraphs.batch_dict
            )
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob > 0.5 else 0
            
            nodes_needed = 0
            first_correct_node = None
            
            if pred == true_label:
                # Already correct with empty graph!
                results['empty_correct'] += 1
                nodes_needed = 0
            else:
                # Add nodes one by one
                for step, (node_idx, importance, node_name) in enumerate(importance_scores, 1):
                    masked_features[node_idx] = entity_features[node_idx]
                    masked_x_dict['entity'] = masked_features
                    
                    logits, _ = cefg_model.hyper_graph_classifier(
                        x_dict=masked_x_dict,
                        edge_index_dict=batched_hypergraphs.edge_index_dict,
                        batch_dict=batched_hypergraphs.batch_dict
                    )
                    prob = torch.sigmoid(logits).item()
                    pred = 1 if prob > 0.5 else 0
                    
                    if pred == true_label:
                        nodes_needed = step
                        first_correct_node = node_name
                        break
                else:
                    # Never became correct - this means baseline was also wrong!
                    nodes_needed = num_entities
                    results['never_correct'] += 1
            
            # Check if ALL nodes were needed (sanity check)
            if nodes_needed == num_entities and nodes_needed > 0:
                results['all_nodes_needed'] += 1
            
            # Record results
            results['nodes_needed'].append(nodes_needed)
            results['total_nodes'].append(num_entities)
            results['fraction_needed'].append(nodes_needed / num_entities if num_entities > 0 else 0)
            results['by_label'][true_label].append(nodes_needed)
            
            if nodes_needed == 1:
                results['one_node_correct'] += 1
            
            results['details'].append({
                'sample_idx': sample_idx,
                'true_label': true_label,
                'total_nodes': num_entities,
                'nodes_needed': nodes_needed,
                'fraction': nodes_needed / num_entities if num_entities > 0 else 0,
                'first_correct_node': first_correct_node,
                'baseline_prob': baseline_prob,
                'baseline_correct': baseline_correct,
                'used_all_nodes': nodes_needed == num_entities,
            })
            
        except Exception as e:
            print(f"Error on sample {sample_idx}: {e}")
            continue
    
    # ========== PRINT RESULTS ==========
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    
    total_valid = len(results['nodes_needed'])
    print(f"\nTotal samples analyzed: {total_valid}")
    
    # Sanity checks
    print(f"\n--- SANITY CHECKS ---")
    print(f"Baseline (full graph) WRONG:  {results['baseline_wrong']}/{total_valid} ({100*results['baseline_wrong']/total_valid:.1f}%)")
    print(f"Never became correct:         {results['never_correct']}/{total_valid} ({100*results['never_correct']/total_valid:.1f}%)")
    print(f"Needed ALL nodes (100%):      {results['all_nodes_needed']}/{total_valid} ({100*results['all_nodes_needed']/total_valid:.1f}%)")
    
    # Empty graph statistics
    print(f"\n--- Bias Check ---")
    print(f"Correct with EMPTY graph (0 nodes): {results['empty_correct']}/{total_valid} ({100*results['empty_correct']/total_valid:.1f}%)")
    
    # One node statistics
    print(f"\n--- Single Node Sufficiency ---")
    print(f"Correct with 1 node: {results['one_node_correct']}/{total_valid} ({100*results['one_node_correct']/total_valid:.1f}%)")
    print(f"Correct with ≤1 node: {results['empty_correct'] + results['one_node_correct']}/{total_valid} ({100*(results['empty_correct'] + results['one_node_correct'])/total_valid:.1f}%)")
    
    # Distribution of nodes needed
    nodes_needed = np.array(results['nodes_needed'])
    print(f"\n--- Nodes Needed Distribution ---")
    print(f"Mean: {nodes_needed.mean():.2f}")
    print(f"Median: {np.median(nodes_needed):.0f}")
    print(f"Std: {nodes_needed.std():.2f}")
    print(f"Min: {nodes_needed.min()}")
    print(f"Max: {nodes_needed.max()}")
    
    # Histogram of counts
    print(f"\n--- Histogram ---")
    max_nodes = min(10, int(nodes_needed.max()) + 1)
    for n in range(max_nodes + 1):
        count = np.sum(nodes_needed == n)
        pct = 100 * count / total_valid
        bar = '█' * int(pct / 2)
        print(f"  {n:2d} nodes: {count:4d} ({pct:5.1f}%) {bar}")
    if nodes_needed.max() > max_nodes:
        # Count samples with >max_nodes but NOT all nodes
        count = np.sum((nodes_needed > max_nodes) & (np.array(results['nodes_needed']) != np.array(results['total_nodes'])))
        pct = 100 * count / total_valid
        print(f"  >{max_nodes:2d} nodes: {count:4d} ({pct:5.1f}%)")
    # Final bucket: ALL nodes (100% of graph)
    all_nodes_count = results['all_nodes_needed']
    pct = 100 * all_nodes_count / total_valid
    bar = '█' * int(pct / 2)
    print(f"  ALL nodes: {all_nodes_count:4d} ({pct:5.1f}%) {bar} ← sanity check")
    
    # By label
    print(f"\n--- By Label ---")
    for lbl, name in [(0, 'CRITICAL'), (1, 'CONSPIRACY')]:
        if results['by_label'][lbl]:
            arr = np.array(results['by_label'][lbl])
            print(f"{name}: mean={arr.mean():.2f}, median={np.median(arr):.0f}, n={len(arr)}")
    
    # Cumulative distribution
    print(f"\n--- Cumulative (what % correct with ≤N nodes) ---")
    for n in range(1, min(6, int(nodes_needed.max()) + 1)):
        cumulative = np.sum(nodes_needed <= n)
        print(f"  ≤{n} nodes: {cumulative}/{total_valid} ({100*cumulative/total_valid:.1f}%)")
    
    # ========== VISUALIZATIONS ==========
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Histogram of nodes needed
    ax = axes[0]
    bins = np.arange(0, min(15, nodes_needed.max() + 2)) - 0.5
    ax.hist(nodes_needed, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(nodes_needed.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {nodes_needed.mean():.1f}')
    ax.axvline(1, color='green', linestyle=':', linewidth=2, label='1 node')
    ax.set_xlabel('Number of Nodes Needed', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title('Distribution: Nodes Needed for Correct Classification', fontsize=12)
    ax.legend()
    ax.set_xticks(range(int(min(15, nodes_needed.max() + 1))))
    
    # 2. Cumulative distribution
    ax = axes[1]
    sorted_nodes = np.sort(nodes_needed)
    cumulative = np.arange(1, len(sorted_nodes) + 1) / len(sorted_nodes) * 100
    ax.plot(sorted_nodes, cumulative, 'b-', linewidth=2)
    ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(90, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(1, color='green', linestyle=':', linewidth=2, label='1 node')
    ax.set_xlabel('Number of Nodes', fontsize=12)
    ax.set_ylabel('Cumulative % Correct', fontsize=12)
    ax.set_title('Cumulative: % Samples Correct with ≤N Nodes', fontsize=12)
    ax.set_xlim(0, min(10, nodes_needed.max()))
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Fraction of graph needed
    ax = axes[2]
    fractions = np.array(results['fraction_needed']) * 100
    ax.hist(fractions, bins=20, edgecolor='black', alpha=0.7, color='coral')
    ax.axvline(fractions.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {fractions.mean():.1f}%')
    ax.set_xlabel('% of Graph Needed', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title('Distribution: Fraction of Graph Needed', fontsize=12)
    ax.legend()
    
    plt.tight_layout()
    
    os.makedirs('visualizations', exist_ok=True)
    save_path = 'visualizations/experiment_nodes_needed.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n✓ Visualization saved to: {save_path}")
    
    # ========== KEY FINDING ==========
    print(f"\n{'='*70}")
    print("KEY FINDING")
    print(f"{'='*70}")
    one_or_zero = results['empty_correct'] + results['one_node_correct']
    print(f"★ {100*one_or_zero/total_valid:.1f}% of samples need AT MOST 1 NODE for correct classification!")
    print(f"  This confirms massive information spillover in the hypergraph architecture.")
    print(f"{'='*70}\n")
    
    return results


def main():
    setup_seed(SEED)
    
    # Initialize wandb
    wandb.init(
        project="causal-conspiracy-detection",
        config={
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "h_dim": H_DIM,
            "g_dim": G_DIM,
            "encoder": ENCODER,
            "alpha_balance": ALPHA_BALANCE,
        }
    )
    
    print("Loading pre-trained cefg model...")
    
    # Initialize embedder
    embedder = BertEmbedder(
        device=device,
        checkpoint_path=None #"models/test_bert/best_model.pt"
    )
    
    # Initialize cefg model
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
    
    # Load pre-trained weights
    cefg_model.load(path="models/best_model.pt")
    print("cefg model loaded!")
    
    # Initialize HyperSCI causal model
    entity_dim = cefg_model.entity_dim
    print(f"Initializing HyperSCI (entity_dim={entity_dim})...")
    
    causal_model = HyperSCI(
        x_dim=entity_dim,
        h_dim=H_DIM,
        g_dim=G_DIM,
        n_out=N_OUT,
        dropout=DROPOUT,
        encoder=ENCODER,
        skip=SKIP,
        num_gnn_layer=NUM_GNN_LAYER,
    )
    
    print(f"HyperSCI parameters: {sum(p.numel() for p in causal_model.parameters()):,}")
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = TextDataset(split="train", 
                          language="en", 
                          device=device,
                          batch_size=BATCH_SIZE,
                          n_process=N_CORES,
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
                          batch_size=BATCH_SIZE,
                          n_process=N_CORES,
                          normalization=False, 
                          stemming=False,
                          lemming=False,
                          remove_stopwords=False,
                          show_logs=False,
                          token_limit=None, # No checkear longitud de tokens
                          with_annotations=False
                          )
    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")
    
    # Create trainer
    os.makedirs('checkpoints/causal', exist_ok=True)
    
    trainer = CausalTrainer(
        cefg_model=cefg_model,
        causal_model=causal_model,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        lr=LR,
        alpha_balance=ALPHA_BALANCE,
    )
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    test_metrics = trainer.train(epochs=EPOCHS, batch_size=BATCH_SIZE)
    
    # Demo: analyze sample texts
    print("\n" + "="*60)
    print("Demo: Analyzing sample texts")
    print("="*60)
    
    samples =  [("Apple is looking at buying U.K. startup for $1 billion", 0)
                                     , ("My neighbor's dog is actually a shapeshifter creature from another planet.", 1)
                                     , ("My neighbor's dog is actually donald trump doing cosplay.", 1)
                                     , ("Android is better than iOS.", 0)
                                     , ("iOS is better than Android.", 0)
                                     , ("Spain is better than France", 0)
                                     , ("Spain is worse than France", 0)
                                     , ("Only psycopaths and reptilians believes that Android is better than iOS or Spain is better than France.", 1)
                                     , ("Trump is a reptilian alien from the planet Zarcon.", 1)
                                     , ("The queen of England is secretly a robot controlled by MI6.", 1)
                                     , ("The vaccines contain microchips to control the population.", 1)
                                     , ("The president of Spain is a time traveler from the future, where every human is controlled by super intelligent Dogs", 1)
                                     , ("Finland does not exist. It is a fabrication created by global governments to control the oceans.", 1)
                                     ]
    
    for text, true_label in samples:
        print(f"\n{'='*60}")
        print(f"Text: {text}")
        print(f"True Label: {'CONSPIRACY' if true_label else 'CRITICAL'}")
        
        # Standard analysis
        result = analyze_sample(cefg_model, causal_model, text)
        print(f"\nClassification: {result['predicted_class']} (prob: {result['classification_prob']:.3f})")
        print("Top causal entities (by ITE):")
        for i, e in enumerate(result['entities'][:5]):
            print(f"  {i+1}. '{e['entity']}': ITE_pred={e['ite_pred']:.4f}, ITE_true={e['ite_true']:.4f}")
        
        # Find minimal subgraph
        print("\n--- Finding Minimal Subgraph (Nodes) ---")
        minimal_result = find_minimal_subgraph(cefg_model, text, true_label, strategy='greedy_add')
        
        if 'error' not in minimal_result:
            print(f"\nMinimal node subgraph compression: {minimal_result['compression']*100:.1f}%")
            print(f"Essential nodes: {minimal_result['minimal_nodes']}")
        
        # Find minimal hyperedges
        print("\n--- Finding Minimal Hyperedges ---")
        minimal_he_result = find_minimal_hyperedges(cefg_model, text, true_label, strategy='greedy_add')
        
        if 'error' not in minimal_he_result:
            print(f"\nMinimal hyperedge compression: {minimal_he_result['compression']*100:.1f}%")
            print(f"Essential hyperedges:")
            for he in minimal_he_result['minimal_hyperedges'][:5]:
                entities_str = ', '.join(he['connected_entities'][:3])
                if len(he['connected_entities']) > 3:
                    entities_str += f" +{len(he['connected_entities'])-3}more"
                print(f"  HE{he['hyperedge_idx']}: [{entities_str}] (imp={he['importance']:.4f})")
    
    # Generate visualizations for 3% of test set
    print("\n" + "="*60)
    print("Generating Node-based Visualizations")
    print("="*60)
    
    vis_stats = generate_visualizations(
        cefg_model=cefg_model,
        test_dataset=test_dataset,
        output_dir='visualizations/node_comparisons',
        sample_ratio=0.03,
        max_samples=50
    )
    
    # Generate hyperedge visualizations
    print("\n" + "="*60)
    print("Generating Hyperedge-based Visualizations")
    print("="*60)
    
    he_vis_stats = generate_hyperedge_visualizations(
        cefg_model=cefg_model,
        test_dataset=test_dataset,
        output_dir='visualizations/hyperedge_comparisons',
        sample_ratio=0.03,
        max_samples=50
    )
    
    # Log visualization stats to wandb
    if vis_stats['compressions']:
        wandb.log({
            'node_vis_mean_compression': np.mean(vis_stats['compressions']),
            'node_vis_std_compression': np.std(vis_stats['compressions']),
            'node_vis_num_samples': vis_stats['successful'],
        })
    
    if he_vis_stats['compressions']:
        wandb.log({
            'hyperedge_vis_mean_compression': np.mean(he_vis_stats['compressions']),
            'hyperedge_vis_std_compression': np.std(he_vis_stats['compressions']),
            'hyperedge_vis_num_samples': he_vis_stats['successful'],
        })
    
    wandb.finish()
    print("\nDone!")


if __name__ == "__main__":
    main()
