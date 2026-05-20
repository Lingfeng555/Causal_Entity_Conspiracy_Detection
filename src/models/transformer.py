import math
import torch
from torch import nn

class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float = 0.1, max_len: int = 10000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerModel(nn.Module):
    def __init__(self,
                 input_dim: int = 512,
                 output_dim: int = 512,
                 transformer_num_layers: int = 3,
                 transformer_num_heads: int = 2,
                 transformer_dim: int = 716,
                 transformer_dropout: float = 0.1,
                 use_positional_encoding: bool = True,
                 ffn_multiplier: int = 4
                 ):
        super(TransformerModel, self).__init__()

        self.use_positional_encoding = use_positional_encoding
        
        self.input_projection = nn.Linear(input_dim, transformer_dim)
        
        if self.use_positional_encoding:
            self.positional_encoding = PositionalEncoding(
                transformer_dim, 
                dropout=transformer_dropout
            )
        else:
            self.input_dropout = nn.Dropout(transformer_dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=transformer_num_heads,
            dim_feedforward=transformer_dim * ffn_multiplier,
            dropout=transformer_dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu',
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_num_layers,
            norm=nn.LayerNorm(transformer_dim)
        )

        self.output_projection = nn.Linear(transformer_dim, output_dim)
        self.use_residual = (input_dim == output_dim)
        
        if self.use_residual:
            # Start with balanced residual (0.5 = equal weight to input and transformer)
            self.residual_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        residual = x if self.use_residual else None
        embedding = self.input_projection(x)
        
        if self.use_positional_encoding:
            embedding = self.positional_encoding(embedding)
        else:
            embedding = self.input_dropout(embedding)

        # attention_mask should be a boolean mask where True = padding positions to ignore
        # This matches PyTorch's src_key_padding_mask convention
        src_key_padding_mask = attention_mask

        transformer_out = self.transformer_encoder(
            embedding, 
            src_key_padding_mask=src_key_padding_mask
        )

        output = self.output_projection(transformer_out)

        if self.use_residual:
            output = output + self.residual_alpha * residual

        return output