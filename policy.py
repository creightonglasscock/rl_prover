"""Compact masked actor-critic for the SOS env. PPO-ready: act() for rollouts,
evaluate_actions() for updates. Invalid actions are masked to zero probability."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, feat_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor, mask: torch.Tensor):
        h = self.trunk(feats)
        logits = self.pi(h).masked_fill(~mask, float("-inf"))
        return logits, self.v(h).squeeze(-1)

    def _dist(self, feats, mask):
        logits, value = self(feats, mask)
        return Categorical(logits=logits), value

    @torch.no_grad()
    def act(self, feats, mask):
        dist, value = self._dist(feats, mask)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate_actions(self, feats, mask, actions):
        dist, value = self._dist(feats, mask)
        return dist.log_prob(actions), dist.entropy(), value
