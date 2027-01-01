"""Encoder definition for the deposited I-JEPA and MAE encoder weights.

Vision transformer, patch 16, 512 x 512 input, width 1,280, 48 blocks, 16 heads, SwiGLU feed-forward,
no attention output projection: 867,557,120 parameters. The classes are copied unchanged from the probe
code used in the paper (probe_v3.py), so the features match those the paper's decoders were trained on.

Input: RGB tensor (B, 3, 512, 512), values in [0, 1] (8-bit pixel / 255), no mean/std normalisation.
Output: list of 4 feature maps (B, 1280, 32, 32) after blocks 11, 23, 35 and 47 (0-based).

    from chronosat_encoder import load_encoder
    enc = load_encoder("ijepa_gpuh2165_encoder.safetensors").eval()
    feats = enc(img)          # img: float tensor in [0, 1]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PARAMS = 867_557_120


class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(in_features, hidden_features, bias=False)
        self.w3 = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SpatialFlashBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * 8 / 3))
        self.heads = heads

    def forward(self, x):
        B, N, C = x.shape
        qkv = (self.qkv(self.norm1(x))
               .reshape(B, N, 3, self.heads, C // self.heads)
               .permute(2, 0, 3, 1, 4))
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + attn.transpose(1, 2).reshape(B, N, C)
        x = x + self.mlp(self.norm2(x))
        return x


class MAEBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.spatial = SpatialFlashBlock(dim, heads)

    def forward(self, x):
        return self.spatial(x)


class ChronoSatEncoder(nn.Module):
    """Emits feature maps at 4 stages (used with a UPerNet decoder in the paper)."""
    def __init__(self, dim=1280, patch_size=16, img_size=512, depth=48, heads=16,
                 feature_stages=(11, 23, 35, 47)):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([MAEBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.feature_stages = feature_stages
        self.dim = dim

    def forward(self, imgs):
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos_embed
        features = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.feature_stages:
                B, N, C = x.shape
                features.append(x.transpose(1, 2).reshape(B, C, self.grid_size, self.grid_size))
        return features


def load_encoder(path, map_location="cpu"):
    """Build the encoder and load deposited weights (.safetensors or .pt) with strict key checking."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(str(path), device=str(map_location))
    else:
        sd = torch.load(path, map_location=map_location, weights_only=True)
    enc = ChronoSatEncoder()
    enc.load_state_dict(sd, strict=True)
    return enc
