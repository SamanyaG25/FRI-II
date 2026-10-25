"""
Behavior cloning policy: a small MLP mapping the current observation to a short
chunk of future actions (the action-sequence idea from Diffusion Policy, without
the diffusion part). Trains in about a minute on a laptop CPU.
"""

import torch
import torch.nn as nn


class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, horizon, hidden=256):
        super().__init__()
        self.obs_dim, self.act_dim, self.horizon = obs_dim, act_dim, horizon
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim * horizon),
        )
        # normalization stats, saved with the checkpoint
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def forward(self, obs):
        x = (obs - self.obs_mean) / self.obs_std
        return self.net(x).view(-1, self.horizon, self.act_dim)

    @torch.no_grad()
    def predict(self, obs):
        """obs: np.ndarray (obs_dim,) -> np.ndarray (horizon, act_dim) in [-1, 1]."""
        out = self(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0]
        return out.clamp(-1, 1).numpy()

    def save(self, path):
        torch.save({"state_dict": self.state_dict(),
                    "config": {"obs_dim": self.obs_dim, "act_dim": self.act_dim,
                               "horizon": self.horizon}}, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu")
        policy = cls(**ckpt["config"])
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()
        return policy
