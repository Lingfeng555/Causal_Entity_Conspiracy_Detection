import torch
import torch.nn as nn
from transformers import BertTokenizerFast, BertModel
import os

class BertEmbedder(nn.Module):
    
    tokenizer: BertTokenizerFast
    model: BertModel
    model_name: str
    embedder_name: str
    embedding_size: int

    def __init__(self, embedder_name: str = "default", model_name: str = "bert-base-uncased", checkpoint_path: str = None, device: str = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        super(BertEmbedder, self).__init__()
        self.model_name = model_name
        self.device = device
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.embedding_size = self.model.config.hidden_size
        self.classifier = nn.Linear(self.model.config.hidden_size, 2)
        self.embedder_name = embedder_name
        # Load checkpoint if provided
        if checkpoint_path:
            self.load(checkpoint_path)
        
        self.to(self.device)

    def forward(self, x: str) -> torch.Tensor:
        '''
        This function is only called for finetuning the model.
        '''
        inputs = self.tokenizer(x, return_tensors="pt", truncation=True, padding=True)
        # move tensor inputs to the appropriate device
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.device)
        outputs = self.model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] token embedding
        logits = self.classifier(cls_embedding)
        return logits

    def tokenize_with_span(self, text: str, span: tuple[int, int]) -> tuple[list[str], list[int]]:
        start, end = span
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, 
                               return_offsets_mapping=True)
        
        # Get token offsets (character positions for each token)
        offset_mapping = inputs['offset_mapping'][0]
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        # Find tokens that overlap with the span
        span_tokens = []
        span_positions = []
        for idx, (token_start, token_end) in enumerate(offset_mapping):
            # Check if token overlaps with span
            if token_start < end and token_end > start and token_start != token_end:
                span_tokens.append(tokens[idx])
                span_positions.append(idx)
        
        return span_tokens, span_positions

    def embed(self, text: str) -> tuple[list[str], torch.Tensor]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)

        # extract tokens on cpu for readability
        tokens_text = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0].cpu())

        # move tensor inputs to device before running model
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        embeddings = outputs.last_hidden_state
        return tokens_text, embeddings
    
    def embed_batch(self, texts: list[str]) -> tuple[list[list[str]], torch.Tensor]:
        inputs = self.tokenizer(texts, return_tensors="pt", truncation=True, padding=True, return_attention_mask=True)

        # convert ids to tokens on cpu so conversion works reliably
        input_ids_cpu = inputs['input_ids'].cpu()
        batch_tokens = [self.tokenizer.convert_ids_to_tokens(ids) for ids in input_ids_cpu]

        # move tensor inputs to device before running model
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.device)
        #print("Check the device of inputs:", inputs['input_ids'].device, "self.device:", self.device, "self.model.device:", next(self.model.parameters()).device)
        outputs = self.model(**inputs)
        embeddings = outputs.last_hidden_state
        return batch_tokens, embeddings

    def save(self, checkpoint_path: str):
        """
        Save the model state dict and configuration.
        
        Args:
            checkpoint_path: Path to save the checkpoint (e.g., "checkpoints/model.pt")
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        
        # Save model state dict, classifier, and metadata
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'classifier_state_dict': self.classifier.state_dict(),
            'model_name': self.model_name,
            'config': self.model.config.to_dict()
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Model saved to {checkpoint_path}")
    
    def load(self, checkpoint_path: str):
        """
        Load the model state dict from a checkpoint.
        
        Args:
            checkpoint_path: Path to the checkpoint file
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
        # Load with strict=False to handle missing/extra keys gracefully
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            
        self.classifier.load_state_dict(checkpoint['classifier_state_dict'], strict=True)

        print(f"Model loaded from {checkpoint_path}")
        self.model.eval()
    
if __name__ == '__main__':
    embedder = BertEmbedder(checkpoint_path="models/finetuned_bert/best_model.pt")
    
    # Test tokenize_with_span
    text = "Elon now confirming what we 've been suspecting . He knew how many bots were on Titter . He knew what would happen with his actions . He 's trapped them in a corner and using chess moves akin to our very own Donald Trump . It 's as if he 's purposely destroying the deep states social media facade right before Durham unleashes hell upon the deep state . I love this movie . https :// t . me / realKarliBonne / 93810 "
    span = (0, 4)  # "Elon"
    tokens, positions = embedder.tokenize_with_span(text, span)
    print(f"Span {span}: '{text[span[0]:span[1]]}'")
    print("Tokens in span:", tokens)
    print("Token positions:", positions)
    
    # Test embed_batch
    tokens_batch, embedding = embedder.embed_batch(["Hello, world!", "This is a test.", "A"])
    print("\nTokens:", tokens_batch)
    print("Embedding shape:", embedding.shape)