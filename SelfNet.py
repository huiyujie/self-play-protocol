import copy

import torch
from torch import nn


class SelfNetLinear(nn.Module):
    def __init__(self, players, n_actions):
        super(SelfNetLinear, self).__init__()
        self.players = players
        self.input_size = (players+1) * players
        # self.emb = nn.EmbeddingBag(7, 3, mode="mean")
        self.online = nn.Sequential(
            nn.EmbeddingBag(7, 20, mode='mean'),
            nn.Linear(20, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

        self.target = copy.deepcopy(self.online)

        for p in self.target.parameters():
            p.requires_grad = False

    def forward(self, x, model, round):
        if model == "online":
            return self.online(x)
        elif model == "target":
            return self.target(x)


class SelfNetConv2D(nn.Module):
    def __init__(self, players, n_actions):
        super(SelfNetConv2D, self).__init__()
        self.players = players
        input_shape = (players, players+1)
        self.online = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(2, 3), stride=1),
            nn.ReLU(),
            nn.Flatten(start_dim=0),
            nn.Linear((input_shape[0]-1)*(input_shape[1]-2)*32, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions),
        )

        self.target = copy.deepcopy(self.online)

        for p in self.target.parameters():
            p.requires_grad = False

    def forward(self, x, model):
        x = torch.reshape(x, (self.players, self.players + 1))
        x = x.unsqueeze(0)
        if model == "online":
            return self.online(x)
        elif model == "target":
            return self.target(x)
