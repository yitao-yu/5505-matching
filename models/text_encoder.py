import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

import config


class TextEncoder(nn.Module):
    def __init__(self, model_name=config.TEXT_ENCODER, embed_dim=config.EMBED_DIM):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.projection = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, config.PROJECTION_DIM),
            nn.ReLU(),
            nn.Linear(config.PROJECTION_DIM, embed_dim),
        )

    def mean_pooling(self, token_embeddings, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

    def forward(self, captions):
        if isinstance(captions, str):
            captions = [captions]
        encoded = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        device = next(self.parameters()).device
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = self.mean_pooling(outputs.last_hidden_state, attention_mask)
        embeddings = self.projection(embeddings)
        return nn.functional.normalize(embeddings, dim=-1)
