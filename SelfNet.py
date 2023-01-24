import copy

import torch
from torch import nn


class SelfNetLinear(nn.Module):
    def __init__(self, players, n_actions):
        super(SelfNetLinear, self).__init__()
        self.input_size = (players+1) * players

        self.online = nn.Sequential(
            nn.Linear(self.input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions),
        )

        self.online_r1 = nn.Sequential(
            nn.Linear(players, 16),
            nn.ReLU(),
            nn.Linear(16, n_actions)
        )

        self.target = copy.deepcopy(self.online)

        self.target_r1 = copy.deepcopy(self.online_r1)

        for p in self.target.parameters():
            p.requires_grad = False

        for p in self.target_r1.parameters():
            p.requires_grad = False

    def forward(self, x, model, round):
        round = 2
        if round == 1:
            if model == "online":
                return self.online_r1(x)
            elif model == "target":
                return self.target_r1(x)
        elif round == 2:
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
