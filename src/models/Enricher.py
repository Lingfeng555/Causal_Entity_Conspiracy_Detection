import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)  # [max_len, d_model]

    def forward(self, x):  # x: [B, T, D]
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)

class Enricher(nn.Module):

    output_dim: int
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    dropout: float
    use_cls: bool
    max_len: int
    padding_value: float
    pooling_output: bool

    posenc: PositionalEncoding
    enc_layer: nn.TransformerEncoderLayer
    encoder: nn.TransformerEncoder
    head: nn.Sequential

    
    def __init__(
        self,
        output_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        use_cls: bool,
        max_len: int,
        padding_value: float,
    ):
        super(Enricher, self).__init__()

        self.use_cls = use_cls
        self.d_model = d_model
        self.max_len = max_len
        self.dim_feedforward = dim_feedforward
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_dim = output_dim
        self.padding_value = padding_value

        # Optional learnable [CLS] token
        if use_cls: self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        else: self.cls_token = None

        self.posenc = PositionalEncoding(d_model, max_len=max_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,   # expect [B, T, D]
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

    def forward(self, x, pad_mask: torch.Tensor | None = None):
        """
        x: [B, T, E] or [T, E]
        pad_mask: [B, T] with True for PAD (ignored positions) — optional
        returns: logits [B]  (use BCEWithLogitsLoss)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # [1, T, E]
        B, T, E = x.shape

        # Optionally prepend CLS
        if self.use_cls:
            cls = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
            x = torch.cat([cls, x], dim=1)          # [B, T+1, D]
            if pad_mask is not None:
                pad_mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad_mask], dim=1)

        # Positional encoding
        x = self.posenc(x)

        # Encoder (key_padding_mask=True means ignore positions where mask is True)
        x = self.encoder(x, src_key_padding_mask=pad_mask)

        return x

    def batch_variable_sequences(
        self,
        sequences: list[torch.Tensor],
        device: torch.device | str | None = None,
    ):
        """
        Recibe:  list de tensores [T, E] con T variable y mismo E.
        Devuelve: x_padded [B, T_max, E], pad_mask [B, T_max] (True = PAD), lengths [B]
        - max_len: si se da, trunca por la derecha a ese máximo.
        - padding_value: valor de relleno (normalmente 0.0).
        - device: opcional (e.g., 'cuda', torch.device('cuda'), etc.)
        """

        # Comprobaciones básicas y extracción de E
        assert len(sequences) > 0, "La lista 'sequences' no puede estar vacía."
        assert sequences[0].dim() == 2, "Cada elemento debe ser un tensor 2D [T, E]."

        assert len({seq.dtype for seq in sequences}) == 1, "Todos los tensores deben tener el mismo dtype."
        for s in sequences:
            assert s.dim() == 2 and s.size(1) == self.d_model, "Todos los tensores deben ser de forma [T, E] con el mismo E."

        # Extraccion de batch size, dtype y dispositivo
        first = sequences[0]
        B = len(sequences)
        dtype = first.dtype
        dev = device if device is not None else first.device

        # Longitudes y T máximo (posible truncado)
        lengths = torch.tensor([s.size(0) for s in sequences], dtype=torch.long)
        T_max = torch.min(lengths.max(), torch.tensor(self.max_len))
        

        # Prealocación
        x_padded = torch.full((B, T_max, self.d_model), fill_value=self.padding_value, dtype=dtype, device=dev)
        pad_mask = torch.ones((B, T_max), dtype=torch.bool, device=dev)  # True = PAD

        # Copia y máscara
        for i, seq in enumerate(sequences):
            t = min(seq.size(0), T_max)
            if t > 0:
                x_padded[i, :t] = seq[:t].to(dev)
                pad_mask[i, :t] = False  # posiciones reales

        return x_padded, pad_mask