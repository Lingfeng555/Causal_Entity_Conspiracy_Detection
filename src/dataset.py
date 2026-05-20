import json
import os
import torch
from typing import List, Optional, Tuple, Literal
from torch.utils.data import Dataset
import re
from nltk.stem import SnowballStemmer
import spacy
import time
from difflib import SequenceMatcher
import polars as pl
from transformers import BertTokenizerFast
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool

from src.models.Embedder import BertEmbedder
from .CustomLogger import CustomLogger

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda": spacy.require_gpu()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class TextDataset(Dataset):

    unique_categories: dict = dict()
    batch_size: int
    preprocess_functions: list
    language: Literal["es", "en"]
    device: Literal["cpu", "gpu"]
    stemmer: SnowballStemmer
    NLP: dict
    normalization: bool
    stemming: bool
    lemming: bool
    remove_stopwords: bool
    for_entitys: bool
    data: list[dict]

    removed_elements = ['"', "'", "“", "”", "‘", "’", 
                        "«", "»", "(", ")", "[", "]", 
                        "{", "}", "¿", "?", "¡", "!", 
                        ",", ".", ";", ":", "-", "_", 
                        "*", "&", "%", "$", "#", "@", 
                        "^", "~", "`", "|", "<", ">", 
                        "/", "\\", "+", "=", "…", 
                        "http", "https", "www" "com", "org", "net", "html",
                        'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
                        'n', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'
                        ]
    
    
    def __init__(self, split : Literal["train", "test", "val"], 
                 language: Literal["es", "en"], 
                 device: Literal["cpu", "gpu"],
                 batch_size: int,
                 n_process: int,
                 normalization: bool = False, 
                 stemming: bool = False, 
                 lemming: bool = False, 
                 remove_stopwords: bool = False,
                 show_logs: bool = True,
                 token_limit: int | None = 512,  
                 for_entitys: bool = False,
                 with_annotations: bool = True          
                 ) -> None:
        """
        To initialize the dataset, we need to specify:
        - split: "train" or "test", the class will load the corresponding dataset file at "data/dataset_{language}_{split}.json"
        - language: "es" or "en", the language of the dataset
        - device: "cpu" or "gpu", the device used to run the dataset preprocessing (lemming and remove_stopwords can be run on GPU since the implementation uses spaCy)
        - batch_size: the batch size used for lemming and remove_stopwords when device is "gpu"
        - n_process: the number of processes used for lemming and remove_stopwords when device is "gpu" indicate the number of GPUs to use, not recommended
        - normalization: whether to apply normalization (lowercase, remove punctuation) web annotation etc
        - stemming: whether to apply stemming (only if normalization is True)
        - lemming: whether to apply lemming (only if normalization is True and stemming is False)
        - remove_stopwords: whether to remove stopwords (only if normalization is True)
        - show_logs: whether to show logs in the console
        """
        
        if device == "gpu":
            spacy.require_gpu()

        self.logger = CustomLogger(f"TextDataset-{language}-{split}", show_logs=show_logs).get_logger()

        # Load the dataset
        with open(f"data/dataset_{language}_{split}.json", "r", encoding="utf-8") as f:
            self.data = json.load(f)

            if token_limit is not None:
                # Use BertTokenizerFast to limit tokens
                tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
                for entry in self.data:
                    tokens = tokenizer.tokenize(entry["text"])
                    if len(tokens) > token_limit:
                        # remove the entry if it exceeds the token limit
                        self.data.remove(entry)
                self.logger.info(f"After token limit filtering, {len(self.data)} entries remain in the dataset.")
                

        original_text = self.data[0]["text"]
        # Initialize logger and properties
        self.language = language

        if stemming:
            self.stemmer = SnowballStemmer(language) if language == "english" else SnowballStemmer("spanish")
        self.for_entitys = for_entitys
        self.normalization = normalization
        self.stemming = stemming
        self.lemming = lemming
        self.remove_stopwords = remove_stopwords
        self.device = device
        self.batch_size = batch_size
        self.split = split
        if self.lemming or self.remove_stopwords:
            self.NLP = {
                "en": spacy.load("en_core_web_trf"),   # transformer pipeline
                "es": spacy.load("es_dep_news_trf"),   # transformer-based Spanish pipeline
            }

        # Analyze unique categories
        if with_annotations: self._check_unique_categories(split, language)

        # Validate the properties settings
        self._validate_settings()
        self._apply_data_transformation(batch_size, n_process)

        post_text = self.data[0]["text"]

        self.logger.info(f"Original text: {' '.join(original_text)}")
        self.logger.info(f"Processed text: {' '.join(post_text)}")

    def _apply_data_transformation(self, batch_size, n_process):
        if self.normalization:
            self.logger.info("Applying normalization...")
            self.data = [self.normalize_entry(entry) for entry in self.data]
        if self.stemming:
            self.logger.info("Applying stemming...")
            self.data = [self.stemming_entry(entry) for entry in self.data]
        if self.lemming:
            match self.device:
                case "cpu":
                    self.logger.info("Applying lemming...")
                    self.data = [self.lemming_entry(entry) for entry in self.data]
                case "gpu":
                    self._gpu_lemming_batch(batch_size=batch_size, n_process=n_process)            
        if self.remove_stopwords:
            match self.device:
                case "cpu":
                    self.logger.info("Removing stopwords...")
                    self.data = [self.remove_stopwords_entry(entry) for entry in self.data]
                case "gpu":
                    self.logger.info("Removing stopwords in batch...")
                    self.remove_stopwords_batch(batch_size=batch_size, n_process=n_process)
        
        if self.normalization or self.stemming or self.lemming or self.remove_stopwords:
            self.data = [self.reorder_annotations(entry) for entry in self.data]

            for entry in self.data:
                for i in range(len(entry["annotations"])):
                    for key in entry["annotations"][i]["span_text"]:
                        if key not in entry["text"]:
                            self.logger.warning(f"Key '{key}' not found in text, got {self.most_similar(entry['text'], key)} instead")
                            entry["annotations"][i]["span_text"] = self.most_similar(entry['text'], key)

    def _validate_settings(self):
        if not self.normalization:
            assert not self.stemming and not self.lemming and not self.remove_stopwords, "If normalization is False, stemming, lemming and remove_stopwords must be False"
        if self.stemming:
            assert not self.lemming, "If stemming is True, lemming must be False"
        if self.lemming:
            assert not self.stemming, "If lemming is True, stemming must be False"

    def _check_unique_categories(self, split, language):
        for entry in self.data:
            if len(entry["annotations"]) != 0:
                for annotation in entry["annotations"]:
                    if annotation["category"] not in self.unique_categories:
                        self.unique_categories[annotation["category"]] = 0
                    self.unique_categories[annotation["category"]] += 1
            else:
                self.logger.info(f"Entry with no annotation category: {entry['id']}")
        self.logger.info(f"Loaded {len(self.data)} entries for {language} {split} dataset. Unique categories ({len(self.unique_categories)}): {self.unique_categories}")
        
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[str, bool, dict]:
        entry = self.data[idx]
        text = entry["text"]
        if type(text) == list:
            text = " ".join(text)
        is_conspiracy = int(entry["category"] == "CONSPIRACY")
        return (text, is_conspiracy) if not self.for_entitys else (text, is_conspiracy, entry["annotations"])

    @staticmethod
    def _replace_word_in_text(text: list[str], word: str, replacement: str) -> list[str]:
        return [replacement if w == word else w for w in text]
    
    @staticmethod
    def _normalize_text(text: str) -> list[str]:
        text = re.split(r"[\n\t/ .,]+", text)
        text = TextDataset._replace_word_in_text(text, "'s", "is")
        text = TextDataset._replace_word_in_text(text, "'ve", "have")
        text = TextDataset._replace_word_in_text(text, "'re", "are")
        
        text = [word.lower() for word in text]

        text = [word for word in text if word not in TextDataset.removed_elements]

        text = [word for word in text if word != '']

        return text
    
    @staticmethod
    def search_start_end(text: str, span_text: str) -> Tuple[int, int]:
        pattern = rf"\b{re.escape(span_text)}\b"
        m = re.search(pattern, text, flags=re.IGNORECASE)
        return m.span() if m else (-1, -1)
    
    @staticmethod
    def normalize_entry(entry: dict) -> dict:
        entry["text"] = TextDataset._normalize_text(entry["text"])
        for i in range(len(entry["annotations"])):
            entry["annotations"][i]["span_text"] = TextDataset._normalize_text(entry["annotations"][i]["span_text"])
            # for key in entry["annotations"][i]["span_text"]:
            #     assert key in entry["text"], f"Key '{key}' not found in text '{entry['text']}'"
            entry["annotations"][i]["start_char"], entry["annotations"][i]["end_char"] = TextDataset.search_start_end(" ".join(entry["text"]), " ".join(entry["annotations"][i]["span_text"]))
        return entry
    
    def stemming_entry(self, entry: dict) -> dict:
        entry["text"] = [self.stemmer.stem(word) for word in entry["text"]]

        for i in range(len(entry["annotations"])):
            entry["annotations"][i]["span_text"] = [self.stemmer.stem(word) for word in entry["annotations"][i]["span_text"]]
        return entry

    def lemming_entry(self, entry: dict) -> dict:
        doc = TextDataset.NLP[self.language](" ".join(entry["text"]))
        entry["text"] = [token.lemma_ for token in doc]

        for i in range(len(entry["annotations"])):
            span_doc = TextDataset.NLP[self.language](" ".join(entry["annotations"][i]["span_text"]))
            entry["annotations"][i]["span_text"] = [token.lemma_ for token in span_doc]
        return entry

    def _gpu_lemming_batch(self, batch_size: int, n_process: int) -> None:
        """Batch lemmatize all document texts and annotation span_texts using spaCy pipeline on GPU.

        Results are written back into self.data in-place.
        """
        self.logger.info("Applying batched lemming (GPU)...")
        docs = [" ".join(entry["text"]) for entry in self.data]

        # Flatten annotation spans and keep mapping for assignment
        ann_texts = [" ".join(a["span_text"]) if len(a["span_text"])>0 else " " for entry in self.data for a in entry["annotations"]]

        # Lemmatize docs and annotations using existing helper
        doc_result = self.spacy_lemmas_batch(docs, batch_size=batch_size, n_process=n_process)
        ann_result = []
        if len(ann_texts) > 0:
            ann_result = self.spacy_lemmas_batch(ann_texts, batch_size=batch_size, n_process=n_process)

        # Assign lemmatized doc texts back
        for i in range(len(self.data)):
            self.data[i]["text"] = doc_result[i].split()

        # Assign lemmatized annotation texts back using a mapping index
        ann_idx = 0
        for i in range(len(self.data)):
            for j in range(len(self.data[i]["annotations"])):
                if ann_idx < len(ann_result):
                    self.data[i]["annotations"][j]["span_text"] = ann_result[ann_idx].split()
                ann_idx += 1

        return None

    def remove_stopwords_entry(self, entry: dict) -> dict:
        doc = TextDataset.NLP[self.language](" ".join(entry["text"]))
        entry["text"] = [token.text for token in doc if not token.is_stop]
        for i in range(len(entry["annotations"])):
            span_doc = TextDataset.NLP[self.language](" ".join(entry["annotations"][i]["span_text"]))
            entry["annotations"][i]["span_text"] = [token.text for token in span_doc if not token.is_stop]
        return entry

    def remove_stopwords_batch(self, batch_size: int, n_process: int) -> None:
        """Batch-process all texts and annotation spans with spaCy to remove stopwords in-place.

        This is substantially faster than calling `remove_stopwords_entry` for each entry because
        spaCy's `nlp.pipe` is used with batching and optional multi-process.
        """
        nlp = TextDataset.NLP[self.language]

        # Process main texts in batch
        docs = [" ".join(entry["text"]) for entry in self.data]
        processed_texts: List[List[str]] = []
        with nlp.select_pipes(disable=["parser", "ner"] if self.language == "en" else ["parser"]):
            for doc in nlp.pipe(docs, batch_size=batch_size, n_process=n_process):
                processed_texts.append([token.text for token in doc if not token.is_stop])

        # Build list of all annotation span_text strings (flattened) and keep mapping
        ann_texts: List[str] = []
        ann_map: List[Tuple[int, int]] = []  # list of (entry_idx, annotation_idx)
        for ei, entry in enumerate(self.data):
            for ai, ann in enumerate(entry["annotations"]):
                ann_texts.append(" ".join(ann["span_text"]))
                ann_map.append((ei, ai))

        processed_ann_texts: List[List[str]] = []
        if len(ann_texts) > 0:
            with nlp.select_pipes(disable=["parser", "ner"] if self.language == "en" else ["parser"]):
                for doc in nlp.pipe(ann_texts, batch_size=batch_size, n_process=n_process):
                    processed_ann_texts.append([token.text for token in doc if not token.is_stop])

        # Assign processed texts and annotations back into self.data
        for i, tokens in enumerate(processed_texts):
            self.data[i]["text"] = tokens

        for (ei, ai), tokens in zip(ann_map, processed_ann_texts):
            self.data[ei]["annotations"][ai]["span_text"] = tokens

        return None

    def reorder_annotations(self, entry: dict) -> dict:
        for i in range(len(entry["annotations"])):
            entry["annotations"][i]["start_char"], entry["annotations"][i]["end_char"] = TextDataset.search_start_end(" ".join(entry["text"]), " ".join(entry["annotations"][i]["span_text"]))
        return entry
    
    def spacy_lemmas_batch(self, texts: List[str], batch_size: int, n_process: int) -> List[str]:
        """Return a list of token lists (lemmas, lowercased, no stopwords/punct)."""
        nlp = self.NLP[self.language]
        out = []

        with nlp.select_pipes(disable=[]):
            for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
                toks = [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop]
                out.append(" ".join(toks)) 
        return out

    def most_similar(self, candidates: List[str], query: str) -> Optional[str]:
        """
        Return the string in `candidates` most similar to `query`.
        Similarity is measured with difflib's SequenceMatcher ratio (0..1).

        - Case-insensitive comparison (preserves original casing in return).
        - Returns None if `candidates` is empty.
        """
        if not candidates:
            return None

        q_norm = query.casefold().strip()
        best_item = None
        best_score = -1.0

        for s in candidates:
            s_norm = s.casefold().strip()
            score = SequenceMatcher(None, q_norm, s_norm).ratio()
            # Tie-breaker: keep the first with the highest score
            if score > best_score:
                best_score = score
                best_item = s

        return best_item

def es_subconjunto(sub, lista):
    return set(sub).issubset(set(lista))

def cos_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
    # Asegurarse de que sean float
    e1 = e1.astype(float)
    e2 = e2.astype(float)

    num = np.dot(e1, e2)              # producto escalar
    den = np.linalg.norm(e1) * np.linalg.norm(e2)  # producto de normas

    if den == 0:
        return 0.0  # por si acaso

    return num / den 

def son_sinonimos(e1, e2, threshold: float = 0.85) -> bool:
    return cos_similarity(e1, e2) >= threshold

def is_component(list1: List[str], list2: List[str]) -> bool:
    """Check if list1 is a component of list2 or vice versa."""
    inter = list(set(list1) & set(list2))
    if len(inter) == 0:
        return False
    else:
        return (len(inter) >= len(list1)/2) or (len(inter) >= len(list2)/2)
    
def generate_none_candidates(entry, tokens, embeddings, max_width: int, existing_entities: List[Tuple]) -> list[dict]:
    """Generate candidate entities that don't overlap with existing annotations.
    
    Args:
        entry: Entry ID
        tokens: List of tokens
        embeddings: Tensor of embeddings
        max_width: Maximum width of candidate spans
        existing_entities: List[(categories, entity_embeddings, entity_tokens, entity_widths)] to check for duplicates in the same entry
    """
    i = len(tokens) - 1
    while i >= 0 and tokens[i] == "[PAD]":
        i -= 1
    tokens = tokens[:i+1]

    rows = []
    start_idx = 1
    end_idx = len(tokens) - 2 
    
    for i in range(start_idx, end_idx - max_width + 1):
        for j in range(i, min(i + max_width, end_idx)):
            candidate_tokens = tokens[i:j+1]
            
            category = "NONE"
            candidate_embeddings = embeddings[i:j+1, :]
            embeddings_list = candidate_embeddings.tolist()
            pooling_list = [max(col) for col in zip(*embeddings_list)]

            can_be_saved = True
            # Check if candidate already exists
            for entities in existing_entities:
                category_e, entity_embeddings_e, entity_tokens_e, entity_width_e = entities
                if (entity_tokens_e == candidate_tokens): # Si los tokens son iguales, es el mismo entity
                    can_be_saved = False
                    break
                else:
                    if (es_subconjunto(candidate_tokens, entity_tokens_e)): # Si los tokens del candidato son un subconjunto de los tokens del entity existente
                        can_be_saved = True
                        category = category_e
                        break
                    elif (es_subconjunto(entity_tokens_e, candidate_tokens)): # Si los tokens del entity existente son un subconjunto de los tokens del candidato
                        if is_component(entity_tokens_e, candidate_tokens): # Si uno tiene al menos la mitad de tokens en comun con el otro, los consideramos sinonimos
                            can_be_saved = True
                            category = category_e
                            break

                        elif son_sinonimos(np.array(entity_embeddings_e), np.array(pooling_list)): # Si las embeddings son similares, son sinonimos guardamos el nuevo candidato con la misma categoria
                            can_be_saved = True
                            category = category_e
                            break

                    
            if can_be_saved:
                row = {
                    "entry": entry,
                    "category": category,
                    "entity_text": "".join(candidate_tokens),
                    "entity_tokens": candidate_tokens,
                    "entity_embeddings": pooling_list,
                    "entity_width": len(candidate_tokens),
                    "cls": embeddings[0, :]
                }
                rows.append(row)
    return rows

class EntitiesDataset(Dataset):

    text_dataset: TextDataset
    embedder: BertEmbedder
    logger: CustomLogger
    max_width: int
    split: Literal["train", "test"]
    batch_size: int
    n_workers: int
    categories: list[str]
    data: pl.DataFrame
    index: int
    save_path : str

    def __init__(self, 
                 text_dataset: TextDataset | None = None, 
                 embedder: BertEmbedder | None = None, 
                 show_logs: bool = True, 
                 max_width: int = 10, 
                 split: Literal["train", "test"] = "train",
                 batch_size: int = 64,
                 n_workers: int = 8,
                 save_path: str = None,
                 filter_percentage: float = 1.0
                 ) -> None:
        super().__init__()
        self.text_dataset = text_dataset
        self.embedder = embedder
        self.max_width = max_width
        self.split = split
        self.batch_size = batch_size
        self.n_workers = n_workers
        self.logger = CustomLogger(f"EntitiesDataset-{split}", show_logs=show_logs).get_logger()
        self.index = 0
        self.filter_percentage = filter_percentage
        self.save_path = save_path
        # Check if all 4 split files exist
        if save_path != None:
            self.save_path = os.path.join(save_path, self.split)
            self.load_existing_data(split)
        else:
            self.create_candidate_data(split)

    def create_candidate_data(self, split):
        self.save_path = os.path.join("data","candidates", self.embedder.embedder_name, self.split)   
        os.makedirs(self.save_path, exist_ok=True)
        assert self.text_dataset is not None, "TextDataset must be provided if candidate parquet files do not exist."
        self.logger.info(f"Generating candidates and saving it in {self.save_path}")
        self.data = {
                "entry": [],
                "category": [],
                "entity_text": [],
                "entity_tokens": [],
                "entity_embeddings": [],
                "entity_width": [],
                "cls": []
            }
        self.logger.info("Registering existing entities...")
        self._register_existing_entities()
        self.logger.info("Generating none entities...")
        self.data = pl.DataFrame(self.data)
        self.save_parquet(self.data)
        self._generatea_parallel_candidates()

        self.load_existing_data(split)

    def save_parquet(self, data: pl.DataFrame):
        data.write_parquet(os.path.join(self.save_path, f"{self.split}_candidates_part_{self.index}.parquet"))
        self.index += 1

    def load_existing_data(self, split):
        self.logger.info(f"Loading existing candidates from split files")

        split_files = os.listdir(self.save_path)
        split_files.sort()

        # Depending on filter_percentage, select a subset of files
        if self.filter_percentage < 1.0:
            total_files = len(split_files)
            files_to_select = int(total_files * self.filter_percentage)
            split_files = split_files[:files_to_select]
            self.logger.info(f"Filtering to {self.filter_percentage*100}% of data: using {files_to_select} out of {total_files} files.")

        # dep
        # Load all splits and concatenate
        split_dataframes = []
        for i, file_path in enumerate(tqdm(split_files, desc="Loading split files", unit="file")):
            df = pl.read_parquet(os.path.join(self.save_path, file_path))
            df = df.with_columns([
                pl.col("entity_embeddings").cast(pl.List(pl.Float32)),
                pl.col("cls").cast(pl.List(pl.Float32))
            ])
            split_dataframes.append(df)
            
        self.data = pl.concat(split_dataframes)
            
        self.categories = self.data["category"].unique().to_list()
        self.categories.sort()
        self.categories.remove("NONE")
        self.categories.append("NONE") # Ensure NONE is the last category

    def _register_existing_entities(self):
        for entry in tqdm(range(len(self.text_dataset)), desc="Registering existing entities", unit="entry"):
            text, is_conspiracy, annotations = self.text_dataset[entry]
            tokens, embeddings = self.embedder.embed(text)
            self.__register_entry(entry, text, annotations, embeddings)

    def __register_entry(self, entry, text, annotations, embeddings):
        for annotation in annotations:
            self.__register_annotation(entry, text, embeddings, annotation)

    def __register_annotation(self, entry, text, embeddings: torch.Tensor, annotation):
        span_text = annotation["span_text"]
        start = annotation["start_char"]
        end = annotation["end_char"]
        category = annotation["category"]

        corresponding_tokens, corresponding_positions = self.embedder.tokenize_with_span(text, (start, end))
        token_embeddings = embeddings[0, corresponding_positions, :]
        assert len(corresponding_tokens) == token_embeddings.shape[0], "Token count and embedding count mismatch"

        if len(corresponding_tokens) > 0 and len(corresponding_tokens) <= self.max_width:
            pooling, _ = torch.max(token_embeddings, dim=0)
            self.data["entry"].append(entry)
            self.data["category"].append(category)
            self.data["entity_text"].append(span_text)
            self.data["entity_tokens"].append(corresponding_tokens)
            self.data["entity_embeddings"].append(pooling.cpu().numpy().tolist())
            self.data["entity_width"].append(len(corresponding_tokens))
            self.data["cls"].append(embeddings[0,0,:].cpu().numpy().tolist())

    def get_entry_by_id(self, entry_id: int) -> List[Tuple]:
        rows = self.data.filter(pl.col("entry") == entry_id)

        entry_ids = rows["entry"].to_list()
        categories = rows["category"].to_list()
        entity_embeddings = rows["entity_embeddings"].to_list()
        entity_tokens= rows["entity_tokens"].to_list()
        cls = rows["cls"].to_list()
        entity_widths = rows["entity_width"].to_list()
        return list(zip(categories, entity_embeddings, entity_tokens, entity_widths))
        
    def _generatea_parallel_candidates(self):
        self.text_dataset.for_entitys = True  # Changed to True to get annotations

        dataloader = DataLoader(self.text_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0, collate_fn=lambda x: x)

        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Processing batches", unit="batch")):
            all_rows = []
            texts = [item[0] for item in batch]
            
            # Batch embed all texts
            tokens_list, embeddings_list = self.embedder.embed_batch(texts)
            
            # Convert embeddings tensor to numpy array
            embeddings_array = embeddings_list.cpu().numpy()

            # Process each entry of the batch in different threads and collect results
            with Pool(processes=self.n_workers) as pool:
                results = pool.starmap(
                    generate_none_candidates,
                    [(batch_idx * self.batch_size + i, tokens_list[i], embeddings_array[i], self.max_width, self.get_entry_by_id(batch_idx * self.batch_size + i)) for i in range(len(texts))]
                )

            all_rows = [row for sublist in results for row in sublist]

            self.save_parquet(pl.DataFrame(all_rows))

    def __len__(self) -> int:
        return self.data.height
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.data.row(idx)
        #Convert category to index
        category = torch.tensor(self.categories.index(row[1]))
        entity_embeddings = torch.tensor(row[4], dtype=torch.float32)
        cls = torch.tensor(row[6], dtype=torch.float32)
        entity_width = torch.clamp(torch.tensor(row[5], dtype=torch.int), min=1, max=self.max_width)
        
        return (category, entity_embeddings, cls, entity_width)
    
def test_time(split:Literal["train", "test"], language: Literal["es", "en"], device: str, batch_size: int, n_process: int):
    time0 = time.time()
    entities_dataset = EntitiesDataset(text_dataset=None, embedder=None, show_logs=True, max_width=10, split=split)
    print(len(entities_dataset), "entities")
    category, entity_embeddings, cls, entity_width = entities_dataset[0]
    print("Sample entity - category:", category, "entity_embeddings shape:", entity_embeddings.shape, "cls shape:", cls.shape, "entity_width:", entity_width)
    time1 = time.time()
    print(f"Time taken: {time1 - time0:.2f} seconds for {language}-{split} dataset using {device} with batch_size={batch_size} and n_process={n_process}")

def build_parquet(split:Literal["train", "test"], language: Literal["es", "en"], device: str, batch_size: int, n_process: int, bert_checkpoint: str):
    time0 = time.time()

    text_dataset = TextDataset(split, 
                          language, 
                          device=device,
                          batch_size=batch_size,
                          n_process=n_process,
                          normalization=False, 
                          stemming=False,
                          lemming=False,
                          remove_stopwords=False,
                          show_logs=True,
                          for_entitys=True
                          )
    #print(text_dataset[0])
    embedder = BertEmbedder(embedder_name="finetuned" if bert_checkpoint else "default", 
                            checkpoint_path=bert_checkpoint)

    entities_dataset = EntitiesDataset(text_dataset=text_dataset, 
                                       embedder=embedder, 
                                       show_logs=True, 
                                       max_width=10, 
                                       split=split,
                                       batch_size=80,
                                       n_workers=80,
                                       save_path=None
                                       )
    time1 = time.time()
    print(f"Time taken: {time1 - time0:.2f} seconds for {language}-{split} dataset using {device} with batch_size={batch_size} and n_process={n_process}")

if '__main__' == __name__:
    build_parquet("train", "en", "gpu", 100, 1, bert_checkpoint=os.path.join("models", "finetuned_bert", "best_model.pt"))
    build_parquet("test", "en", "gpu", 100, 1, bert_checkpoint=os.path.join("models", "finetuned_bert", "best_model.pt"))
    build_parquet("train", "en", "gpu", 100, 1, bert_checkpoint=None)
    build_parquet("test", "en", "gpu", 100, 1, bert_checkpoint=None)
