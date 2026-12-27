"""
P9-M (2026-12-03): three networks designed for fatigue / vigilance, plugged into the same protocol as the other
deep models (vig/models.py: eegnet_train -- 8 electrodes, nested LOSO, inner-CV epochs 1-20 and EMA alpha, the same
losses, the same Euclidean alignment as the other raw-EEG networks). Changes needed to fit the protocol are listed in
RESULTS.md (P9-M) and in the docstrings below.

  VIGNet            Ko et al., IEEE BCI 2020 (github.com/wko1014/VIGNet, TensorFlow, no licence file) -- re-implemented
                    here in PyTorch from the paper and the published architecture; no code copied. Input: DE features.
  InterpretableCNN  Cui et al., IEEE TNNLS 2023, doi 10.1109/TNNLS.2022.3147208 (github.com/cuijiancorbin/
                    EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN, CC0 1.0).
  EEG-Deformer      Ding et al., IEEE JBHI 2024, doi 10.1109/JBHI.2024.3504604 (github.com/yi-ding-cs/EEG-Deformer).
                    The Deformer classes below are adapted from models/EEGDeformer.py of that repository
                    (changes: einops replaced by reshape/permute, input shape and output head as below) and are
                    distributed under its licence, reproduced here:

    CBCR License 1.0

    Copyright 2022 Centre for Brain Computing Research (CBCR)

    Redistribution and use for non-commercial purpose in source and binary forms, with or without modification, are
    permitted provided that the following conditions are met:
    1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
    disclaimer.
    2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
    following disclaimer in the documentation and/or other materials provided with the distribution.
    3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
    products derived from this software without specific prior written permission.
    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
    INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
    WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import torch
import torch.nn.functional as F
from torch import nn


# ----------------------------------------------------------------------------- VIGNet
class VIGNet(nn.Module):
    """VIGNet (Ko et al. 2020). Input [B, C, F]: per-window DE, C electrodes x F bands (the original: 17 x 25 2-Hz bands
    of SEED-VIG; here the 8 x 4 DE of Ridge-8). Three [conv (1x5) gated by multi-head residual spectro-spatial attention
    (MHRSSA)] blocks, a spatial conv (C x 1, 20 filters), flatten, linear head; leaky ReLU (TF default slope 0.2).
    Changes: (i) the (1x5) convolutions use 'same' padding along the band axis (with 4 bands three 'valid' 1x5 convs are
    impossible); (ii) the attention convolutions are trainable layers of the model (the TF code builds them inside call(),
    so they are re-initialised at every forward pass); (iii) the L1/L2 kernel regulariser of the TF code is not added to
    its loss there either, so it is not used; the loss and output non-linearity are those of the other networks."""

    def __init__(self, n_ch, n_band, n_out, n_filt=10, n_head=10, n_spat=20, kern=5):
        super().__init__()
        self.n_ch, self.n_head = n_ch, n_head
        pad = (0, kern // 2)
        ins = (1, n_filt, n_filt)
        self.convs = nn.ModuleList([nn.Conv2d(i, n_filt, (1, kern), padding=pad) for i in ins])
        # MHRSSA: n_head spatial convs (C x 1, C filters each) == one conv with n_head * C filters, then a depthwise
        # (1 x kern) conv per head and a softmax over the heads
        self.att_sp = nn.ModuleList([nn.Conv2d(i, n_head * n_ch, (n_ch, 1)) for i in ins])
        self.att_dw = nn.ModuleList([nn.Conv2d(n_head, n_head, (1, kern), padding=pad, groups=n_head) for _ in ins])
        self.conv4 = nn.Conv2d(n_filt, n_spat, (n_ch, 1))
        self.fc = nn.Linear(n_spat * n_band, n_out)

    def _att(self, k, x):
        a = self.att_sp[k](x)                                       # [B, H*C, 1, F]
        a = a.reshape(x.shape[0], self.n_head, self.n_ch, x.shape[-1])   # [B, H, C, F]
        return torch.softmax(self.att_dw[k](a), dim=1)

    def forward(self, x):
        h = x.unsqueeze(1)                                          # [B, 1, C, F]
        for k in range(3):
            att = self._att(k, h)
            h = F.leaky_relu(self.convs[k](h), 0.2) * att
        h = F.leaky_relu(self.conv4(h), 0.2)                        # [B, 20, 1, F]
        return self.fc(h.flatten(1))


# ----------------------------------------------------------------------------- InterpretableCNN
class InterpretableCNN(nn.Module):
    """InterpretableCNN (Cui et al. 2023), as in the authors' InterpretableCNN.py: pointwise (spatial) conv C x 1 with
    N1 = 16 filters, depthwise temporal conv (1 x 64, d = 2 per map), ReLU, batch norm, global average pooling, linear.
    Changes: input 8 x 1024 (8 s at 128 Hz) instead of 30 x 384; output 1 (regression) or 3 classes (logits; the
    LogSoftmax + NLL of the original equals cross-entropy on logits); batch norm keeps running statistics
    (the original normalises each test subject with the statistics of all its windows, which would use future
    windows in real time)."""

    def __init__(self, n_ch, n_t, n_out, N1=16, d=2, kern=64):
        super().__init__()
        self.pointwise = nn.Conv2d(1, N1, (n_ch, 1))
        self.depthwise = nn.Conv2d(N1, d * N1, (1, kern), groups=N1)
        self.bn = nn.BatchNorm2d(d * N1)
        self.fc = nn.Linear(d * N1, n_out)

    def forward(self, x):
        h = self.depthwise(self.pointwise(x.unsqueeze(1)))
        h = self.bn(F.relu(h))
        return self.fc(h.mean(dim=(2, 3)))


# ----------------------------------------------------------------------------- EEG-Deformer (CBCR License 1.0)
class _FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class _Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout)) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class _Transformer(nn.Module):
    def cnn_block(self, in_chan, kernel_size, dp):
        return nn.Sequential(nn.Dropout(p=dp),
                             nn.Conv1d(in_chan, in_chan, kernel_size=kernel_size, padding=int(0.5 * (kernel_size - 1))),
                             nn.BatchNorm1d(in_chan), nn.ELU(), nn.MaxPool1d(kernel_size=2, stride=2))

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, in_chan, fine_grained_kernel=11, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            dim = int(dim * 0.5)
            self.layers.append(nn.ModuleList([_Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                                              _FeedForward(dim, mlp_dim, dropout=dropout),
                                              self.cnn_block(in_chan, fine_grained_kernel, dropout)]))
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        dense = []
        for attn, ff, cnn in self.layers:
            x_cg = self.pool(x)
            x_cg = attn(x_cg) + x_cg
            x_fg = cnn(x)
            dense.append(torch.log(torch.mean(x_fg.pow(2), dim=-1)))     # (b, in_chan)
            x = ff(x_cg) + x_fg
        return torch.cat((x.reshape(x.size(0), -1), torch.cat(dense, dim=-1)), dim=-1)


class _Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=1, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class Deformer(nn.Module):
    """EEG-Deformer (Ding et al. 2024), the repository's fatigue configuration: 64 temporal kernels, depth 4
    (num_layers 6 - 2), heads = mlp_dim = dim_head = 16, dropout 0.5, temporal kernel Odd[0.1 fs] = 13 at 128 Hz.
    Changes: input 8 x 1024 (8 s at 128 Hz) instead of 30 x 384; output 1 (regression) or 3 classes."""

    def __init__(self, *, num_chan, num_time, temporal_kernel=13, num_kernel=64, num_classes, depth=4, heads=16,
                 mlp_dim=16, dim_head=16, dropout=0.5):
        super().__init__()
        pad = (0, int(0.5 * (temporal_kernel - 1)))
        self.cnn_encoder = nn.Sequential(
            _Conv2dWithConstraint(1, num_kernel, (1, temporal_kernel), padding=pad, max_norm=2),
            _Conv2dWithConstraint(num_kernel, num_kernel, (num_chan, 1), padding=0, max_norm=2),
            nn.BatchNorm2d(num_kernel), nn.ELU(), nn.MaxPool2d((1, 2), stride=(1, 2)))
        dim = int(0.5 * num_time)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_kernel, dim))
        self.transformer = _Transformer(dim=dim, depth=depth, heads=heads, dim_head=dim_head, mlp_dim=mlp_dim,
                                        dropout=dropout, in_chan=num_kernel, fine_grained_kernel=temporal_kernel)
        last = int(dim * 0.5 ** depth)
        self.mlp_head = nn.Sequential(nn.Linear(num_kernel * last + num_kernel * depth, num_classes))

    def forward(self, eeg):
        x = self.cnn_encoder(eeg.unsqueeze(1))                      # (b, k, 1, t/2)
        x = x.reshape(x.shape[0], x.shape[1], -1) + self.pos_embedding
        return self.mlp_head(self.transformer(x))


class CausalGRU(nn.Module):
    """Temporal baseline added 2026-12-22 (not a published network): one GRU layer over the per-window DE of the last c
    windows (real time: current and past windows only, start of a session padded with its first window), dropout, linear
    read-out of the last state. Input [B, C, c * F] as gathered by vig.models._gather from DE [N, C, F]; F = 4 bands.
    Fixed before running: c = 38 windows (5 min), 32 hidden units, z-scored DE clipped to +-10; epochs (1-20) and the EMA by
    the same inner CV as every other network."""

    def __init__(self, n_ch, n_t, n_out, n_band=4, hidden=32, drop=0.5):
        super().__init__()
        self.n_band = n_band
        self.gru = nn.GRU(n_ch * n_band, hidden, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hidden, n_out)

    def forward(self, x):
        B, C, T = x.shape
        h = x.reshape(B, C, T // self.n_band, self.n_band).permute(0, 2, 1, 3).reshape(B, T // self.n_band, C * self.n_band)
        return self.fc(self.drop(self.gru(h.clamp(-10, 10))[0][:, -1]))
