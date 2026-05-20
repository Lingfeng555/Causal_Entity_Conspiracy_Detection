import torch
import polars as pl

from src.dataset import EntitiesDataset

# 1) Cargar dataset
dataset = EntitiesDataset(
    embedder=None,
    text_dataset=None,
    split="train",
    filter_percentage=1.0,
    save_path="data/candidates/",
)

df = dataset.data.filter(
    pl.col("entry") < 20
)

entity_list = df["entity_embeddings"].to_list()  # list[list[float]]
cls_list    = df["cls"].to_list()               # list[list[float]]

# 2) Convertir a tensores [N, D]
entity_tensor = torch.tensor(entity_list, dtype=torch.float32)  # (N, D_entity)
cls_tensor    = torch.tensor(cls_list,    dtype=torch.float32)  # (N, D_cls)

print("entity_tensor.shape:", entity_tensor.shape)
print("cls_tensor.shape:", cls_tensor.shape)

# 3) Concatenar cls + entity → [N, D_cls + D_entity]
combined = torch.cat([cls_tensor, entity_tensor], dim=1)  # (N, D_total)

# 4) Guardar en TSV para Embedding Projector (sin cabecera)
with open("entity_embeddings.tsv", "w", encoding="utf-8") as f:
    for row in combined:  # row es [D_total]
        vec = row.tolist()
        line = "\t".join(f"{x:.6f}" for x in vec)
        f.write(line + "\n")

df_with_tokens = df.with_columns(
    pl.col("entity_tokens").list.join(" ").alias("entity_tokens_str")
)

meta_cols = ["category", "entity_text", "entry", "entity_width", "entity_tokens_str"]
meta_df = df_with_tokens.select(meta_cols)

meta_df.write_csv(
    "metadata.tsv",
    separator="\t",
    include_header=True
)