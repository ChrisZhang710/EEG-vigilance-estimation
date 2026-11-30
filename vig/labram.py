"""
LaBraM-Base (Jiang et al., ICLR 2024): EEG foundation model with channel-name position embeddings.

The transformer below is a trimmed copy of modeling_finetune.py from https://github.com/935963004/LaBraM (MIT licence,
(c) 2024 Weibang Jiang; licence text in licenses/LaBraM_MIT.txt; itself based on BEiT-v2 / timm).
The released pre-training checkpoint (checkpoints/labram-base.pth, 96.6 MB) is read with torch.load(weights_only=True)
(numpy scalars / argparse.Namespace allow-listed), and only the 'student.' encoder weights are used. Parameter names
are unchanged, so the encoder loads with strict=True.

Input convention: 200 Hz, 1-s patches of 200 samples, units of 100 uV (as the authors' fine-tuning scripts), electrode
names from the 10-20 list. Head: mean over patch tokens -> LayerNorm (initialised from the pre-training final norm)
-> linear, as LaBraM's use_mean_pooling fine-tuning head.
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'models' / 'pretrained' / 'labram' / 'labram-base.pth'
STUDENT = ROOT / 'models' / 'pretrained' / 'labram' / 'labram-base-student.pt'
PATCH = 200
STANDARD_1020 = [
    'FP1', 'FPZ', 'FP2', 'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10',
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10',
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10',
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10',
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10',
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10',
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2', 'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2']


def student_state():
    """Encoder weights from the released checkpoint (cached as a plain tensor file)."""
    if STUDENT.exists():
        return torch.load(STUDENT, map_location='cpu', weights_only=True)
    allow = [np.core.multiarray.scalar, np.dtype, argparse.Namespace,
             type(np.dtype('float64')), type(np.dtype('int64')), type(np.dtype('float32'))]
    with torch.serialization.safe_globals(allow):
        ck = torch.load(CKPT, map_location='cpu', weights_only=True)
    sd = {k[len('student.'):]: v for k, v in ck['model'].items()
          if k.startswith('student.') and not k.startswith('student.lm_head') and k != 'student.mask_token'}
    torch.save(sd, STUDENT)
    return sd


class _Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        hd = dim // heads
        self.scale = hd ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.LayerNorm(hd, eps=1e-6)
        self.k_norm = nn.LayerNorm(hd, eps=1e-6)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).type_as(v), self.k_norm(k).type_as(v)
        x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.proj(x.transpose(1, 2).reshape(B, N, -1))


class _Block(nn.Module):
    def __init__(self, dim=200, heads=10, init_values=0.1, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, dim * 4)
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        self.dp = drop_path

    def _drop(self, x):
        if not self.training or self.dp == 0:
            return x
        keep = (torch.rand(x.shape[0], 1, 1, device=x.device) >= self.dp).to(x.dtype)
        return x * keep / (1 - self.dp)

    def forward(self, x):
        x = x + self._drop(self.gamma_1 * self.attn(self.norm1(x)))
        return x + self._drop(self.gamma_2 * self.mlp(self.norm2(x)))


class _TemporalConv(nn.Module):
    def __init__(self, out_chans=8):
        super().__init__()
        self.conv1 = nn.Conv2d(1, out_chans, kernel_size=(1, 15), stride=(1, 8), padding=(0, 7))
        self.norm1 = nn.GroupNorm(4, out_chans)
        self.conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm2 = nn.GroupNorm(4, out_chans)
        self.conv3 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out_chans)

    def forward(self, x):                                   # [B, N, A, T] -> [B, N*A, 200]
        B, N, A, T = x.shape
        x = x.reshape(B, N * A, T).unsqueeze(1)
        x = F.gelu(self.norm1(self.conv1(x)))
        x = F.gelu(self.norm2(self.conv2(x)))
        x = F.gelu(self.norm3(self.conv3(x)))              # [B, C, NA, T']
        return x.permute(0, 2, 3, 1).reshape(B, N * A, -1)


class LaBraMNet(nn.Module):
    """[B, C, T] (200 Hz, units of 100 uV, T a multiple of 200) + electrode names -> [B, n_out]."""

    def __init__(self, ch_names, n_out, pretrained=True, depth=12, dim=200, heads=10, drop_path=0.1):
        super().__init__()
        self.patch_embed = _TemporalConv()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 129, dim))
        self.time_embed = nn.Parameter(torch.zeros(1, 16, dim))
        dpr = np.linspace(0, drop_path, depth)
        self.blocks = nn.ModuleList([_Block(dim, heads, drop_path=float(d)) for d in dpr])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        if pretrained:
            self.load_state_dict(student_state(), strict=True)
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc_norm.load_state_dict(self.norm.state_dict())
        self.norm = nn.Identity()
        self.head = nn.Linear(dim, n_out)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        idx = [0] + [STANDARD_1020.index(c.upper()) + 1 for c in ch_names]
        self.register_buffer('input_chans', torch.tensor(idx), persistent=False)

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(('head.', 'fc_norm.'))]

    def head_parameters(self):
        return list(self.head.parameters()) + list(self.fc_norm.parameters())

    def layer_decay_groups(self, lr, decay, wd):
        """P8: the LaBraM authors' fine-tuning recipe -- layer-wise learning-rate decay (embeddings = layer 0,
        block i = layer i + 1, head = depth + 1; lr x decay^(depth + 1 - layer)), no weight decay on biases,
        norms and the cls / position / time embeddings."""
        depth = len(self.blocks)
        groups = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith('blocks.'):
                lid = int(n.split('.')[1]) + 1
            elif n.startswith(('head.', 'fc_norm.')):
                lid = depth + 1
            else:
                lid = 0
            no_wd = p.ndim == 1 or n.endswith('.bias') or n in ('cls_token', 'pos_embed', 'time_embed')
            g = groups.setdefault((lid, no_wd), {'params': [], 'lr': lr * decay ** (depth + 1 - lid),
                                                 'weight_decay': 0.0 if no_wd else wd})
            g['params'].append(p)
        return list(groups.values())

    def forward(self, x):
        B, C, T = x.shape
        A = T // PATCH
        x = self.patch_embed(x.view(B, C, A, PATCH))
        pe = self.pos_embed[:, self.input_chans]
        pos = pe[:, 1:, :].unsqueeze(2).expand(B, -1, A, -1).flatten(1, 2)
        tim = self.time_embed[:, :A, :].unsqueeze(1).expand(B, C, -1, -1).flatten(1, 2)
        x = torch.cat((self.cls_token.expand(B, -1, -1) + pe[:, :1], x + pos + tim), dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.fc_norm(x[:, 1:].mean(1)))
