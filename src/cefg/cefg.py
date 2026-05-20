from typing import Literal
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData, Batch
import json

from src.models.Enricher import Enricher
from src.models.HyperLinkClassifier import HyperLinkClassifier
from src.models.HypergraphClasifier import HypergraphClassifier
from src.models.Embedder import BertEmbedder

# CEFG: Causal Entity Framing Graph model 
class CEFG(nn.Module):
    max_span_width: int
    dropout_rate: float
    num_hyperlink: int
    num_span_type: int
    entity_dim: int
    hyperlink_features_dim: int
    gumbel_sigmoid_tau: float
    gumbel_sigmoid_hard: bool
    hyper_link_classifier_hidden_dim: list[int]
    hyper_link_classifier_activation: nn.Module


    enricher: Enricher
    span_width_embeddings: nn.Embedding
    span_type_embeddings: nn.Embedding
    dropout: nn.Dropout
    span_classifier: nn.Linear  
    entity_proyector: nn.Linear
    hyper_link_classifier: HyperLinkClassifier
    mlp: nn.Sequential
    hyper_graph_classifier: HypergraphClassifier
    embedder: BertEmbedder

    def __init__(self, 
                 embedder: BertEmbedder, 
                 max_span_width: int,
                 dropout_rate: float,
                 num_hyperlink: int,
                 num_span_type: int,
                 entity_dim: int,
                 hyperlink_features_dim: int,
                 enricher_n_heads: int,
                 enricher_num_layers: int,
                 enricher_dim_feedforward: int,
                 enricher_use_cls: bool,
                 enricher_max_len: int,
                 enricher_padding_value: float,
                 hyper_link_classifier_hidden_dim: list[int],
                 hyper_link_classifier_activation: nn.Module,
                 gumbel_sigmoid_tau: float, 
                 gumbel_sigmoid_hard: bool,
                 hgt_num_layers: int,
                 hyper_graph_hidden_dim: int,
                 hyper_graph_out_dim: int,
                 hyper_graph_heads: int,
                 hyper_graph_dropout: float,
                 num_outputs: int, 
                 hyper_graph_feature_extractor: Literal['HyperGAT', 'HyperHGT'],
                 ):
        super(CEFG, self).__init__()
        
        self.max_span_width = max_span_width
        self.dropout_rate = dropout_rate
        self.num_hyperlink = num_hyperlink
        self.num_span_type = num_span_type
        self.entity_dim = entity_dim
        self.hyperlink_features_dim = hyperlink_features_dim
        self.gumbel_sigmoid_tau = gumbel_sigmoid_tau
        self.gumbel_sigmoid_hard = gumbel_sigmoid_hard
        self.hyper_link_classifier_hidden_dim = hyper_link_classifier_hidden_dim
        self.no_entity_found_register = []
        self.no_hyperedge_found_register = []
        self.hyper_link_classifier_activation = hyper_link_classifier_activation
        self.enricher_n_heads = enricher_n_heads
        self.enricher_num_layers = enricher_num_layers
        self.enricher_dim_feedforward = enricher_dim_feedforward
        self.enricher_use_cls = enricher_use_cls
        self.enricher_max_len = enricher_max_len
        self.enricher_padding_value = enricher_padding_value
        self.hgt_num_layers = hgt_num_layers
        self.hyper_graph_hidden_dim = hyper_graph_hidden_dim
        self.hyper_graph_out_dim = hyper_graph_out_dim
        self.hyper_graph_heads = hyper_graph_heads
        self.hyper_graph_dropout = hyper_graph_dropout
        self.num_outputs = num_outputs
        self.hyper_graph_feature_extractor = hyper_graph_feature_extractor

        # create learned embeddings for each span width [0, 1, ..., max_span_width]
        embedding_size = embedder.embedding_size # should match the embedder's output size
        self.span_width_embeddings = nn.Embedding(max_span_width + 1, embedding_size)

        self.span_type_embeddings = nn.Embedding(num_span_type + 1, embedding_size) # Unused yet

        self.dropout = nn.Dropout(dropout_rate)

        self.span_classifier =  nn.Linear(3 * embedding_size, num_span_type+1)
        
        self.entity_proyector = nn.Linear(embedding_size * 2, entity_dim)
        
        self.enricher = Enricher(
            output_dim = entity_dim,
            d_model = entity_dim,
            nhead = enricher_n_heads,
            num_layers = enricher_num_layers,
            dim_feedforward= enricher_dim_feedforward,
            dropout=dropout_rate,
            use_cls = enricher_use_cls,
            max_len = enricher_max_len,
            padding_value=enricher_padding_value,
        )

        self.hyper_link_classifier = HyperLinkClassifier(
            entity_dim=entity_dim,
            hidden_dim=hyper_link_classifier_hidden_dim,
            num_hyperlink=num_hyperlink,
            activation=hyper_link_classifier_activation,
            dropout_rate=dropout_rate,
            tau=gumbel_sigmoid_tau,
            hard=gumbel_sigmoid_hard,
            hyperlink_features_dim=hyperlink_features_dim
        )

        self.hyper_graph_classifier = HypergraphClassifier(
            entity_in_dim = entity_dim,
            hyper_in_dim = hyperlink_features_dim,
            hidden_dim = hyper_graph_hidden_dim,
            out_dim = hyper_graph_out_dim,
            heads = hyper_graph_heads,
            dropout = hyper_graph_dropout,
            num_classes = num_outputs,
            feature_extractor = hyper_graph_feature_extractor,
            num_layers = hgt_num_layers,
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._xavier_initialization()
        self.to(self.device)

        self.embedder = embedder # Embedder should be already initialized outside

        self.describe()

    def describe(self):
        print("cefg Model initialized. Number of parameters: ", sum(p.numel() for p in self.parameters() if p.requires_grad))
        print(f" - Embedder: {sum(p.numel() for p in self.embedder.parameters() if p.requires_grad)}, device: {next(self.embedder.parameters()).device}")
        print(f" - Enricher: {sum(p.numel() for p in self.enricher.parameters() if p.requires_grad)}, device: {next(self.enricher.parameters()).device}")
        print(f" - HyperLinkClassifier: {sum(p.numel() for p in self.hyper_link_classifier.parameters() if p.requires_grad)}, device: {next(self.hyper_link_classifier.parameters()).device}")
        print(f" - Hyper_graph_classifier: {sum(p.numel() for p in self.hyper_graph_classifier.parameters() if p.requires_grad)}, device: {next(self.hyper_graph_classifier.parameters()).device}")
        print(f" - Entity Proyector: {sum(p.numel() for p in self.entity_proyector.parameters() if p.requires_grad)}, device: {next(self.entity_proyector.parameters()).device}")
        print(f" - Span Classifier: {sum(p.numel() for p in self.span_classifier.parameters() if p.requires_grad)}, device: {next(self.span_classifier.parameters()).device}")
        print ("----------------------------------------")

    def _xavier_initialization(self, nonlinearity="linear"):
        gain = nn.init.calculate_gain(nonlinearity)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if m.weight is not None:
                    nn.init.xavier_uniform_(m.weight, gain=gain)  # pesos
                if m.bias is not None:
                    nn.init.zeros_(m.bias)                        # sesgos
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)     # típico para embeddings
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)                       # gamma = 1
                if m.bias is not None:
                    nn.init.zeros_(m.bias)                        # beta = 0
    
    def _reset_not_found_registers(self):
        self.no_entity_found_register = []
        self.no_hyperedge_found_register = []

    def __find_entities(self, x_i):
        '''
        Does not receives a batch dimension.
        Receives: (1D List of tokens, tensor of token representations [T, E])
        Returns: (List of candidate spans, tensor of span representations [S, E])
        '''
        tokens, embeddings = x_i
        cls = embeddings[0]
        start = 1
        L = tokens.index('[SEP]')


        candidate_spans_list = []
        span_embeddings_list = []
        candidate_pos_list = []
        span_classification = []

        i = start
        k = self.max_span_width

        if L - start < self.max_span_width:
            k = L - start
        while k >= 1:
            if i == L:
                break
            candidate_width_embeddings = self.span_width_embeddings(torch.tensor([k], device=self.device)).squeeze(0)

            candidate_tokens = tokens[i:i + k]
            candidate_embeddings = embeddings[i:i + k]
            candidate_pos = (i, i + k)
            
            #print(f"i={i}, width={k}, L={L}, candidate_tokens={candidate_tokens}")
            assert "[SEP]" not in candidate_tokens and "[PAD]" not in candidate_tokens, "Candidate tokens should not contain [SEP] or [PAD] tokens."

            candidate_span_embedding = torch.max(candidate_embeddings, dim=0).values
            span_representation = torch.cat((cls, candidate_span_embedding, candidate_width_embeddings), dim=-1)
            span_classification_logits = self.span_classifier(span_representation)

            span_type = torch.argmax(span_classification_logits).item()

            if span_type != self.num_span_type: # not 'no_span'
                #type_embedding = self.span_type_embeddings(torch.tensor([span_type], device=self.device)).squeeze(0)
                candidate_spans_list.append(candidate_tokens)
                span_embeddings_list.append(
                    self.entity_proyector(torch.cat((cls, candidate_span_embedding), dim=-1)))
                candidate_pos_list.append(candidate_pos)
                span_classification.append(span_classification_logits)

                if (L - (i + k) ) < k:
                    k = L - (i + k)
                    i = L - k
                elif len(candidate_pos_list) == 0 and k > 1:
                        k = k - 1
                        i = start
                else: 
                    i = i + k
            else:
                if i + k >= L:
                    k = L - (i + 1)
                else:
                    i = i + 1
        if len(span_embeddings_list) == 0:
            span_embeddings_list.append(torch.zeros(self.entity_dim, device=self.device))
            self.no_entity_found_register.append(1)
        else:
            self.no_entity_found_register.append(0)
        span_embeddings_list = torch.stack(span_embeddings_list)
        
        return candidate_spans_list, span_embeddings_list, candidate_pos_list, span_classification

    def __find_all_entities_unfiltered(self, x_i):
        '''
        Extract ALL possible spans without filtering - for causal analysis.
        Returns both accepted and rejected spans with their selection status.
        
        Returns: 
            all_spans: List of (tokens, embedding, pos, is_selected, span_type)
            selected_spans_list: Same as __find_entities output
        '''
        tokens, embeddings = x_i
        cls = embeddings[0]
        start = 1
        L = tokens.index('[SEP]')
        
        all_spans = []  # ALL spans, including rejected
        selected_spans_list = []
        selected_embeddings_list = []
        selected_pos_list = []
        
        # Generate ALL possible spans (exhaustive)
        for width in range(1, min(self.max_span_width + 1, L - start + 1)):
            for i in range(start, L - width + 1):
                candidate_tokens = tokens[i:i + width]
                if "[SEP]" in candidate_tokens or "[PAD]" in candidate_tokens:
                    continue
                    
                candidate_embeddings = embeddings[i:i + width]
                candidate_pos = (i, i + width)
                
                candidate_width_embeddings = self.span_width_embeddings(
                    torch.tensor([width], device=self.device)).squeeze(0)
                candidate_span_embedding = torch.max(candidate_embeddings, dim=0).values
                
                # Get entity embedding
                entity_embedding = self.entity_proyector(
                    torch.cat((cls, candidate_span_embedding), dim=-1))
                
                # Get span classification
                span_representation = torch.cat(
                    (cls, candidate_span_embedding, candidate_width_embeddings), dim=-1)
                span_classification_logits = self.span_classifier(span_representation)
                span_type = torch.argmax(span_classification_logits).item()
                
                is_selected = (span_type != self.num_span_type)
                
                all_spans.append({
                    'tokens': candidate_tokens,
                    'embedding': entity_embedding,
                    'pos': candidate_pos,
                    'is_selected': is_selected,
                    'span_type': span_type,
                    'span_logits': span_classification_logits,
                })
                
                if is_selected:
                    selected_spans_list.append(candidate_tokens)
                    selected_embeddings_list.append(entity_embedding)
                    selected_pos_list.append(candidate_pos)
        
        return all_spans, selected_spans_list, selected_embeddings_list, selected_pos_list

    def forward_with_all_spans(self, x):
        '''
        Like forward(), but also returns ALL candidate spans (including rejected ones).
        This is for analyzing whether cefg's filtering is doing causal selection.
        '''
        self._reset_not_found_registers()

        with torch.no_grad():
            x = self.embedder.embed_batch(x)

        tokens, embeddings = x
        embeddings = embeddings.to(self.device)
        
        batch_size = embeddings.size(0)
        
        all_spans_batch = []
        selected_entities = []
        selected_spans_info = []
        
        for i in range(batch_size):
            all_spans, sel_spans, sel_embeds, sel_pos = self.__find_all_entities_unfiltered(
                (tokens[i], embeddings[i]))
            
            all_spans_batch.append(all_spans)
            selected_spans_info.append({'spans': sel_spans, 'pos': sel_pos})
            
            if len(sel_embeds) == 0:
                sel_embeds = [torch.zeros(self.entity_dim, device=self.device)]
                self.no_entity_found_register.append(1)
            else:
                self.no_entity_found_register.append(0)
            
            selected_entities.append(torch.stack(sel_embeds))
        
        # Continue with normal forward for selected entities
        x_padded, pad_mask = self.enricher.batch_variable_sequences(selected_entities, device=self.device)
        
        logits = self.enricher(x_padded, pad_mask=pad_mask)
        enriched_cls = logits[:, 0, :]
        entities = logits[:, 1:, :]

        hyperlink_logits, hyperlink_features = self.hyper_link_classifier(entities, pad_mask, enriched_cls)

        batched_hypergraphs = self._build_hypergraphs(
            entity_embeddings=entities,
            hyper_links=hyperlink_logits,
            hyperlink_features=hyperlink_features,
            pad_mask=pad_mask
        )

        hyper_graph_logits, batched_convoluted_graph = self.hyper_graph_classifier(
            x_dict=batched_hypergraphs.x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        
        return {
            'y': hyper_graph_logits,
            'batched_hypergraphs': batched_hypergraphs,
            'all_spans_batch': all_spans_batch,  # ALL spans including rejected
            'selected_spans_info': selected_spans_info,
        }

    def _get_consecutive_combinations(self, x):
        tokens, embeddings = x
        embeddings = embeddings.to(self.device) 

        assert len(tokens) == embeddings.size(0), "Batch size of tokens and embeddings must match."
        assert all(len(t) == embeddings.size(1) for t in tokens), "Sequence lengths must match."

        batch_size, seq_len, _ = embeddings.size()

        list_entity_embeddings = []
        list_candaidate_spans = []
        list_candidate_pos = []
        list_spans_classification = []
        
        for i in range(batch_size):
            candidates_spans, spans_embeddings, candidates_pos_list, spans_classification = self.__find_entities((tokens[i], embeddings[i]))
            #print(f"Found {len(candidate_spans)} candidate spans in sample {i}.")
            list_entity_embeddings.append(spans_embeddings)
            list_candaidate_spans.append(candidates_spans)
            list_candidate_pos.append(candidates_pos_list)
            list_spans_classification.append(spans_classification)

        return list_entity_embeddings, {"candidate_spans": list_candaidate_spans, "candidate_pos": list_candidate_pos, "spans_classification": list_spans_classification}
    
    def _build_hypergraphs(
        self,
        entity_embeddings: torch.Tensor,   # [B, N, D]
        hyper_links: torch.Tensor,        # [B, N, num_hyperlink] con 0/1
        hyperlink_features: torch.Tensor, # [num_hyperlink, F]
        pad_mask: torch.Tensor,           # [B, N], 1 = PAD
    ) -> Batch:
        """
        Devuelve: Batch de PyG con:
        - data['entity'].x: [N_total, D] embeddings de entidades (sin padding)
        - data['hyperedge'].x: [E_total, F] embeddings de hiperedges (sin padding)
        - data['entity', 'incidence', 'hyperedge'].edge_index: [2, M] aristas de entidad a hiperedge
        - data['hyperedge', 'rev_incidence', 'entity'].edge_index: [2, M] aristas de hiperedge a entidad
        """
        batch_size, num_padded_entity, entity_embedding_dim = entity_embeddings.size()
        device = entity_embeddings.device

        ret = []

        for i in range(batch_size):
            data = HeteroData()

            # nº de entidades reales (asumes padding al final)
            num_pad = pad_mask[i].sum().item()
            num_entity = int(num_padded_entity - num_pad)

            # [N_real, D]
            unpadded_entity_embeddings = entity_embeddings[i, :num_entity, :]
            # [N_real, num_hyperlink]
            unpadded_hyper_links = hyper_links[i, :num_entity, :]

            # Filtrado de hiperenlaces sin entidades
            hyper_mask = unpadded_hyper_links.any(dim=0)          # [num_hyperlink]
            unpadded_hyper_links = unpadded_hyper_links[:, hyper_mask]  # [N_real, E_i]
            hyper_x = hyperlink_features[i][hyper_mask]              # [E_i, F]
            num_hyper_i = hyper_x.size(0)

            data['entity'].x = unpadded_entity_embeddings         # [N_real, D]
            data['hyperedge'].x = hyper_x                         # [E_i, F]

            # Construcción de aristas
            #    H[i,j] = 1  => entity i pertenece a hyperedge j
            idx = unpadded_hyper_links.nonzero(as_tuple=False)    # [M, 2] (entity_idx, hyper_idx)

            if idx.numel() == 0:
                # sin aristas → grafito vacío
                self.no_hyperedge_found_register.append(1)
                edge_index_n2h = torch.empty(2, 0, dtype=torch.long, device=device)
                edge_index_h2n = torch.empty(2, 0, dtype=torch.long, device=device)
            else:
                self.no_hyperedge_found_register.append(0)
                entity_idx = idx[:, 0]
                hyper_idx = idx[:, 1]

                edge_index_n2h = torch.stack([entity_idx, hyper_idx], dim=0).to(device)
                edge_index_h2n = torch.stack([hyper_idx, entity_idx], dim=0).to(device)

            data['entity', 'incidence', 'hyperedge'].edge_index = edge_index_n2h
            data['hyperedge', 'rev_incidence', 'entity'].edge_index = edge_index_h2n

            ret.append(data)

        ret = Batch.from_data_list(ret)
        return ret
    
    def update_gumbel_tau(self, new_tau: float):
        self.gumbel_sigmoid_tau = new_tau
        self.hyper_link_classifier.gumbel_sigmoid.tau = new_tau
    
    def get_current_gumbel_tau(self) -> float:
        return self.gumbel_sigmoid_tau
    
    def save(self, path: str):

        torch.save(self.state_dict(), path)
    
        hiperparameters = { 
                 "max_span_width": self.max_span_width,
                 "dropout_rate": self.dropout_rate,
                 "num_hyperlink": self.num_hyperlink,
                 "num_span_type": self.num_span_type,
                 "entity_dim": self.entity_dim,
                 "hyperlink_features_dim": self.hyperlink_features_dim,
                 "enricher_n_heads": self.enricher_n_heads,
                 "enricher_num_layers": self.enricher_num_layers,
                 "enricher_dim_feedforward": self.enricher_dim_feedforward,
                 "enricher_use_cls": self.enricher_use_cls,
                 "enricher_max_len": self.enricher_max_len,
                 "enricher_padding_value": self.enricher_padding_value,
                 "hyper_link_classifier_hidden_dim": self.hyper_link_classifier_hidden_dim,
                 "hyper_link_classifier_activation": self.hyper_link_classifier_activation.__class__.__name__.lower(),
                 "gumbel_sigmoid_tau": self.gumbel_sigmoid_tau, 
                 "gumbel_sigmoid_hard": self.gumbel_sigmoid_hard,
                 "hgt_num_layers": self.hgt_num_layers,
                 "hyper_graph_hidden_dim": self.hyper_graph_hidden_dim,
                 "hyper_graph_out_dim": self.hyper_graph_out_dim,
                 "hyper_graph_heads": self.hyper_graph_heads,
                 "hyper_graph_dropout": self.hyper_graph_dropout,
                 "num_outputs": self.num_outputs, 
                 "hyper_graph_feature_extractor": self.hyper_graph_feature_extractor
        }
        folder = "/".join(path.split("/")[:-1])

        with open(f"{folder}/hiperparameters.json", "w") as f:
            json.dump(hiperparameters, f, indent=4)
    
    def load(self, path: str):
        self.load_state_dict(torch.load(path, map_location=self.device))

    def forward(self, x):
        '''
        Receives: (2D List of tokens, batch tensors of token representations [B, T, E])
        Returns: (3D List of tokens, 4D tensor of relation logits [B, S, S, C])
        '''
        self._reset_not_found_registers()

        with torch.no_grad():
            x = self.embedder.embed_batch(x)

        x, entities_info = self._get_consecutive_combinations(x)

        x_padded, pad_mask = self.enricher.batch_variable_sequences(x, device=self.device)
        
        # Store PRE-enricher features (raw BERT entity spans, before self-attention mixing)
        pre_enricher_entities = x_padded[:, 1:, :]  # Skip CLS token

        logits = self.enricher(x_padded, pad_mask=pad_mask)
        enriched_cls = logits[:, 0, :] # Better hyperlink Features with enriched CLS ?? nope
        entities = logits[:, 1:, :]

        hyperlink_logits, hyperlink_features = self.hyper_link_classifier(entities, pad_mask, enriched_cls)

        batched_hypergraphs = self._build_hypergraphs(
            entity_embeddings=entities,
            hyper_links=hyperlink_logits,
            hyperlink_features=hyperlink_features,
            pad_mask=pad_mask
        )
        
        # Also build hypergraphs with PRE-enricher features for causal analysis
        pre_enricher_hypergraphs = self._build_hypergraphs(
            entity_embeddings=pre_enricher_entities,
            hyper_links=hyperlink_logits,
            hyperlink_features=hyperlink_features,
            pad_mask=pad_mask
        )

        assert entities.size(0) == batched_hypergraphs.num_graphs, "Batch size mismatch between entities and hypergraphs."
        
        hyper_graph_logits, batched_convoluted_graph = self.hyper_graph_classifier(
            x_dict=batched_hypergraphs.x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        y = hyper_graph_logits

        return y, entities_info, batched_hypergraphs, batched_convoluted_graph, self.no_entity_found_register, self.no_hyperedge_found_register, hyperlink_logits, pre_enricher_hypergraphs

    def forward_with_entity_mask(self, x, entity_mask=None):
        '''
        Like forward(), but can mask specific entities AFTER BERT but BEFORE Enricher.
        
        Args:
            x: Input texts
            entity_mask: List of lists, one per sample. Each inner list contains 
                        indices of entities to MASK (set to zero).
                        If None, no masking is applied.
        
        This allows testing causal effects at the post-BERT level.
        '''
        self._reset_not_found_registers()

        with torch.no_grad():
            x = self.embedder.embed_batch(x)

        entity_embeddings_list, entities_info = self._get_consecutive_combinations(x)
        
        # Apply entity mask BEFORE enricher (right after BERT extraction)
        if entity_mask is not None:
            for batch_idx, mask_indices in enumerate(entity_mask):
                if mask_indices:
                    for ent_idx in mask_indices:
                        if ent_idx < entity_embeddings_list[batch_idx].size(0):
                            entity_embeddings_list[batch_idx][ent_idx] = 0.0

        x_padded, pad_mask = self.enricher.batch_variable_sequences(entity_embeddings_list, device=self.device)
        
        # Continue with normal forward
        logits = self.enricher(x_padded, pad_mask=pad_mask)
        enriched_cls = logits[:, 0, :]
        entities = logits[:, 1:, :]

        hyperlink_logits, hyperlink_features = self.hyper_link_classifier(entities, pad_mask, enriched_cls)

        batched_hypergraphs = self._build_hypergraphs(
            entity_embeddings=entities,
            hyper_links=hyperlink_logits,
            hyperlink_features=hyperlink_features,
            pad_mask=pad_mask
        )

        hyper_graph_logits, batched_convoluted_graph = self.hyper_graph_classifier(
            x_dict=batched_hypergraphs.x_dict,
            edge_index_dict=batched_hypergraphs.edge_index_dict,
            batch_dict=batched_hypergraphs.batch_dict
        )
        
        return hyper_graph_logits, entities_info, batched_hypergraphs
    
 
    def classify(self, x):
        self.eval()
        with torch.no_grad():
            logits, entities_info, batched_hypergraphs, batched_convoluted_graph, no_entity_found_register, no_hyperedge_found_register = self.forward(x)
            probabilities = torch.sigmoid(logits)
        return probabilities