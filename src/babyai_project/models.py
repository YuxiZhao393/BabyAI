"""The three released policies; state-dict keys match the original experiments."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import WORDS


def average_language(model, mission):
    mask = (mission != 0).unsqueeze(-1)
    return (model.words(mission) * mask).sum(1) / mask.sum(1).clamp_min(1)


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('image_scale', torch.tensor([10., 5., 2.]).view(1, 3, 1, 1))
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Flatten())
        self.words = nn.Embedding(len(WORDS), 32, padding_idx=0)
        self.hidden = nn.Linear(32 * 7 * 7 + 32 + 4, 128)
        self.output = nn.Linear(128, 7)

    def forward(self, image, mission, direction):
        visual = self.vision(image.permute(0, 3, 1, 2).float() / self.image_scale)
        features = torch.cat([visual, average_language(self, mission),
                              F.one_hot(direction.long(), 4).float()], dim=1)
        return self.output(F.relu(self.hidden(features)))


class FiLMPolicy(Baseline):
    def __init__(self):
        super().__init__()
        self.film = nn.ModuleList([nn.Linear(32, 2 * channels) for channels in (16, 32)])
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, image, mission, direction):
        language = average_language(self, mission)
        visual = image.permute(0, 3, 1, 2).float() / self.image_scale
        for index, modulator in zip((0, 2), self.film):
            visual = self.vision[index](visual)
            gamma, beta = modulator(language).chunk(2, dim=1)
            visual = F.relu((1 + gamma[:, :, None, None]) * visual + beta[:, :, None, None])
        features = torch.cat([visual.flatten(1), language,
                              F.one_hot(direction.long(), 4).float()], dim=1)
        return self.output(F.relu(self.hidden(features)))


class SpatialAttention(Baseline):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 32)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)

    def visual_attention(self, image, language):
        visual = image.permute(0, 3, 1, 2).float() / self.image_scale
        features = self.vision[:4](visual).flatten(2)
        scores = (features * self.query(language).unsqueeze(-1)).sum(1) / math.sqrt(32)
        attention = scores.softmax(dim=1)
        gate = 1 + 49 * (attention - 1 / 49)
        return (features * gate[:, None, :]).flatten(1), attention

    def forward(self, image, mission, direction):
        language = average_language(self, mission)
        visual, _ = self.visual_attention(image, language)
        features = torch.cat([visual, language, F.one_hot(direction.long(), 4).float()], dim=1)
        return self.output(F.relu(self.hidden(features)))


def build_model(variant):
    return {'baseline': Baseline, 'film': FiLMPolicy, 'spatial_attention': SpatialAttention}[variant]()
