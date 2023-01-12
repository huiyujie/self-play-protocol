import copy

import torch
from torch import nn


class SelfNetLinear(nn.Module):
    def __init__(self, players, n_actions):
        super(SelfNetLinear, self).__init__()
        self.input_size = (players+3) * players

        self.online = nn.Sequential(
            nn.Linear(self.input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

        self.target = copy.deepcopy(self.online)

        for p in self.target.parameters():
            p.requires_grad = False

    def forward(self, x, model):
        if model == "online":
            return self.online(x)
        elif model == "target":
            return self.target(x)


class SelfNetConv2D(nn.Module):
    def __init__(self, players, n_actions):
        super(SelfNetConv2D, self).__init__()
        self.players = players

        self.online = nn.Sequential(
            # Input 3x4
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(2, 3), stride=1, padding=1),
            # 4x4
            nn.ReLU(),
            nn.AvgPool2d(2, stride=2),
            # 2x2x32
            nn.Flatten(start_dim=0),
            # 1x 128
            nn.Linear(2*2*32, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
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
