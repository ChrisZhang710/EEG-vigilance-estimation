"""
CBraMod (Wang et al., ICLR 2025, arXiv:2412.07236): criss-cross transformer EEG foundation model.

The backbone below is a trimmed copy of models/cbramod.py and models/criss_cross_transformer.py from
https://github.com/wjq-learning/CBraMod (MIT licence, (c) 2025 Jiquan Wang; licence text in
licenses/CBraMod_MIT.txt). Parameter names are unchanged so the released checkpoint
(huggingface.co/weighting666/CBraMod, pretrained_weights.pth) loads with strict=True.

Input convention of the checkpoint: 200 Hz, 1-s patches of 200 samples, amplitude in units of 100 uV.
Fine-tuning head: average over channels and patches, then a linear layer (the authors' 'avgpooling' option),
which keeps the head small (201 / 603 parameters) for cross-subject transfer.
"""
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'pretrained' / 'cbramod' / 'pretrained_weights.pth'
PATCH = 200


class _EncoderLayer(nn.Module):
    def __init__(self, d_model=200, nhead=8, dim_feedforward=800, dropout=0.1):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(d_model // 2, nhead // 2, dropout=dropout, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(d_model // 2, nhead // 2, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _sa(self, x):
        bz, ch, pn, d = x.shape
        xs = x[..., :d // 2].transpose(1, 2).contiguous().view(bz * pn, ch, d // 2)    # spatial: across channels
        xt = x[..., d // 2:].contiguous().view(bz * ch, pn, d // 2)                    # temporal: across patches
        xs = self.self_attn_s(xs, xs, xs, need_weights=False)[0].view(bz, pn, ch, d // 2).transpose(1, 2)
        xt = self.self_attn_t(xt, xt, xt, need_weights=False)[0].view(bz, ch, pn, d // 2)
        return self.dropout1(torch.cat((xs, xt), dim=3))

    def forward(self, x):
        x = x + self._sa(self.norm1(x))
        return x + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(x))))))


class _Encoder(nn.Module):
    def __init__(self, layer, n):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])

    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x


class _PatchEmbedding(nn.Module):
    def __init__(self, in_dim=200, d_model=200):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(nn.Conv2d(d_model, d_model, kernel_size=(19, 7), padding=(9, 3),
                                                           groups=d_model))
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU())
        self.spectral_proj = nn.Sequential(nn.Linear(in_dim // 2 + 1, d_model), nn.Dropout(0.1))

    def forward(self, x):
        bz, ch, pn, ps = x.shape
        mx = x.contiguous().view(bz, 1, ch * pn, ps)
        emb = self.proj_in(mx).permute(0, 2, 1, 3).contiguous().view(bz, ch, pn, self.d_model)
        spec = torch.abs(torch.fft.rfft(mx.view(bz * ch * pn, ps).float(), dim=-1, norm='forward'))
        emb = emb + self.spectral_proj(spec.to(emb.dtype).view(bz, ch, pn, ps // 2 + 1))
        return emb + self.positional_encoding(emb.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class CBraModBackbone(nn.Module):
    def __init__(self, d_model=200, n_layer=12, nhead=8, dim_feedforward=800):
        super().__init__()
        self.patch_embedding = _PatchEmbedding(PATCH, d_model)
        self.encoder = _Encoder(_EncoderLayer(d_model, nhead, dim_feedforward), n_layer)
        self.proj_out = nn.Sequential(nn.Linear(d_model, PATCH))       # pre-training head (unused when fine-tuning)

    def forward(self, x):
        return self.encoder(self.patch_embedding(x))


class CBraModNet(nn.Module):
    """[B, C, T] (T a multiple of 200, 200 Hz, units of 100 uV) -> [B, n_out]."""

    def __init__(self, n_out, pretrained=True, drop=0.1):
        super().__init__()
        self.backbone = CBraModBackbone()
        if pretrained:
            sd = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
            self.backbone.load_state_dict(sd, strict=True)
        self.backbone.proj_out = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(200, n_out))

    def forward(self, x):
        b, c, t = x.shape
        f = self.backbone(x.view(b, c, t // PATCH, PATCH))
        return self.head(f.mean(dim=(1, 2)))


# ----------------------------------------------------------------------------- linear probe (frozen backbone)
def embed(kind, channels, bs=256):
    """Frozen pre-trained backbone -> per-channel embedding averaged over the 8 patches: [N, C, 200].
    kind: 'offline' (zero-phase filter) | 'causal' (causal filter, real time). Cached in data/raw_cache/."""
    import numpy as np
    from .constants import DATA
    from .data import load_raw
    tag = 'all17' if len(channels) == 17 else 'g' + str(len(channels))
    path = DATA / 'raw_cache' / f'cbramod_emb_{kind}_{tag}.npy'
    if path.exists():
        return np.load(path)
    X = load_raw(kind, None, list(channels), mode='none', fs=200)
    torch.backends.cudnn.benchmark = True
    m = CBraModNet(1).cuda().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).cuda()
            b, c, t = x.shape
            out.append(m.backbone(x.view(b, c, t // PATCH, PATCH)).mean(2).float().cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    np.save(path, E)
    return E
