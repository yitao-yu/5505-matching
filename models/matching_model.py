import torch
import torch.nn as nn
import torch.nn.functional as F

from models.image_encoder import ImageEncoder
from models.text_encoder import TextEncoder
import config


class MatchingModel(nn.Module):
    def __init__(self, embed_dim=config.EMBED_DIM):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(embed_dim=embed_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / config.TEMPERATURE)))

    def encode_image(self, images):
        return self.image_encoder(images)

    def encode_text(self, captions):
        return self.text_encoder(captions)

    def forward(self, images, captions):
        img_embeds = self.encode_image(images)
        txt_embeds = self.encode_text(captions)

        logit_scale = self.logit_scale.exp()
        logits_i2t = logit_scale * img_embeds @ txt_embeds.t()
        logits_t2i = logit_scale * txt_embeds @ img_embeds.t()

        labels = torch.arange(images.size(0), device=images.device)
        loss_i2t = F.cross_entropy(logits_i2t, labels)
        loss_t2i = F.cross_entropy(logits_t2i, labels)
        loss = (loss_i2t + loss_t2i) / 2

        return loss, img_embeds, txt_embeds
