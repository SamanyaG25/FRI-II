"""
Image-based behavior cloning policy with action chunking.

Inputs (and ONLY these):
    * camera images from color_sort_env.IMG_SIZES (top, front, wrist), uint8 RGB
    * proprioception: the robot's own state (grasp point, commanded grasp point,
      grip level, hand closure). No object poses, colors or bin positions.

Output: a chunk of `horizon` future actions (dx, dy, dz, grip) in [-1, 1].

Each camera has its own small conv encoder ending in a spatial-softmax layer
(learned 2-D keypoints, good for "where is the thing") plus global average pooling
(good for "what color is it"). Features are concatenated with proprioception and
fed to an MLP.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from color_sort_env import IMG_SIZES, PROPRIO_DIM

CAMERAS = tuple(IMG_SIZES)


class SpatialSoftmax(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        p = F.softmax(x.flatten(2), dim=-1).view(b, c, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        return torch.cat([(p.sum(3) * ys).sum(2), (p.sum(2) * xs).sum(2)], dim=1)   # (b, 2c)


class Encoder(nn.Module):
    def __init__(self, ch=32, keypoints=32):
        super().__init__()

        def block(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.ReLU())

        self.conv = nn.Sequential(block(3, ch, 1), block(ch, ch, 2), block(ch, 2 * ch, 1),
                                  block(2 * ch, 2 * ch, 2), block(2 * ch, 2 * ch, 1))
        self.kp = nn.Conv2d(2 * ch, keypoints, 1)
        self.ss = SpatialSoftmax()
        self.out_dim = 2 * keypoints + 2 * ch

    def forward(self, img):
        f = self.conv(img)
        return torch.cat([self.ss(self.kp(f)), f.mean((2, 3))], dim=1)


class BCPolicy(nn.Module):
    def __init__(self, act_dim=4, horizon=4, hidden=512):
        super().__init__()
        self.act_dim, self.horizon = act_dim, horizon
        self.encoders = nn.ModuleDict({c: Encoder() for c in CAMERAS})
        feat = sum(e.out_dim for e in self.encoders.values()) + PROPRIO_DIM
        self.head = nn.Sequential(
            nn.Linear(feat, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim * horizon))
        self.register_buffer("prop_mean", torch.zeros(PROPRIO_DIM))
        self.register_buffer("prop_std", torch.ones(PROPRIO_DIM))

    def forward(self, images, proprio):
        """images: dict camera -> float (B,3,H,W) in [0,1]; proprio: (B, PROPRIO_DIM)."""
        feats = [self.encoders[c](images[c]) for c in CAMERAS]
        feats.append((proprio - self.prop_mean) / self.prop_std)
        return self.head(torch.cat(feats, dim=1)).view(-1, self.horizon, self.act_dim)

    @torch.no_grad()
    def predict(self, images, proprio):
        """images: dict camera -> uint8 (H,W,3); proprio: (PROPRIO_DIM,) -> (horizon, act_dim) in [-1, 1]."""
        dev = self.prop_mean.device
        imgs = {c: torch.from_numpy(np.ascontiguousarray(images[c])).to(dev).permute(2, 0, 1)[None].float() / 255.0
                for c in CAMERAS}
        out = self(imgs, torch.as_tensor(proprio, dtype=torch.float32, device=dev)[None])[0]
        return out.clamp(-1, 1).cpu().numpy()

    def save(self, path):
        torch.save({"state_dict": self.state_dict(),
                    "config": {"act_dim": self.act_dim, "horizon": self.horizon}}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location="cpu")
        policy = cls(**ckpt["config"])
        policy.load_state_dict(ckpt["state_dict"])
        return policy.to(device).eval()
