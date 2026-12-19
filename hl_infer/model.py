"""HighlightNet: our own audio-video fusion model (trained by us; copied unchanged from hl/model.py).

Input per clip: frozen video tokens [T,768] (VideoMAE) and audio tokens [T,768] (AST).
  1) Projection + learned intra-clip position embedding per modality.
  2) Intra-clip encoder depending on `fusion`:
       'video' | 'audio' : self-attention over a single modality
       'concat'          : late fusion, one transformer per modality, pooled vectors are concatenated
       'xattn'           : bidirectional cross-attention blocks (video queries audio and vice versa)
  3) If `temporal`: transformer over the sequence of clips (position = real time in seconds).
  4) Heads: play type (multi-label, 7 classes) and `important` (binary).

Deployed checkpoints:
  model/best.pt     fusion='concat', temporal=False, T=16 (8 tokens of the play + 8 of the 7 s after it)
  model/detector.pt fusion='xattn',  temporal=True,  T=8, n_play=1 (dense pitch detector)
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

PLAY_CLASSES = ['ball', 'strike', 'swing', 'hit', 'foul', 'in play', 'no activity']


class XAttnBlock(nn.Module):
    """q-modality attends to kv-modality (cross), then self-attention + FFN (pre-norm)."""
    def __init__(self, d, h, p):
        super().__init__()
        self.nq, self.nkv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.self_ = nn.TransformerEncoderLayer(d, h, 2 * d, p, batch_first=True, norm_first=True, activation='gelu')

    def forward(self, q, kv, need_weights=False):
        a, w = self.cross(self.nq(q), self.nkv(kv), self.nkv(kv), need_weights=need_weights)
        x = self.self_(q + a)
        return x, w


def time_encoding(t, d):
    """Sinusoidal encoding of times (seconds) -> [.., d]."""
    half = d // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    ang = t.unsqueeze(-1) / 4.0 * freqs
    return torch.cat([ang.sin(), ang.cos()], -1)


class HighlightNet(nn.Module):
    def __init__(self, fusion='xattn', temporal=True, d=256, heads=4, n_clip_layers=2, n_temp_layers=2,
                 p=0.2, in_dim=768, T=8, n_play=len(PLAY_CLASSES)):
        super().__init__()
        self.fusion, self.temporal, self.d = fusion, temporal, d
        self.use_v = fusion in ('video', 'concat', 'xattn')
        self.use_a = fusion in ('audio', 'concat', 'xattn')
        def proj():
            return nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(p), nn.Linear(in_dim, d))
        if self.use_v:
            self.pv, self.pos_v = proj(), nn.Parameter(torch.randn(1, T, d) * 0.02)
        if self.use_a:
            self.pa, self.pos_a = proj(), nn.Parameter(torch.randn(1, T, d) * 0.02)
        enc = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True,
                                                                      norm_first=True, activation='gelu'), n_clip_layers)
        if fusion == 'xattn':
            self.v2a = nn.ModuleList([XAttnBlock(d, heads, p) for _ in range(n_clip_layers)])
            self.a2v = nn.ModuleList([XAttnBlock(d, heads, p) for _ in range(n_clip_layers)])
        else:
            if self.use_v: self.ev = enc()
            if self.use_a: self.ea = enc()
        cd = 2 * d if fusion in ('concat', 'xattn') else d
        self.clip_out = nn.Sequential(nn.LayerNorm(cd), nn.Linear(cd, d), nn.GELU(), nn.Dropout(p))
        if temporal:
            self.temp = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True,
                                                                        norm_first=True, activation='gelu'), n_temp_layers)
        self.norm = nn.LayerNorm(d)
        self.head_play = nn.Linear(d, n_play)
        self.head_imp = nn.Linear(d, 1)

    def encode_clips(self, v, a, modality_drop=0.0, return_attn=False):
        """v,a: [N,T,768] -> [N,d]"""
        attn = None
        if self.use_v: xv = self.pv(v) + self.pos_v
        if self.use_a: xa = self.pa(a) + self.pos_a
        if self.fusion == 'xattn':
            if self.training and modality_drop > 0:  # randomly drops one modality (training-time robustness)
                N = xv.shape[0]
                r = torch.rand(N, device=xv.device)
                xv = xv * (r >= modality_drop / 2).float().view(N, 1, 1)
                xa = xa * ((r < modality_drop / 2) | (r >= modality_drop)).float().view(N, 1, 1)
            for bv, ba in zip(self.v2a, self.a2v):
                nv, attn = bv(xv, xa, need_weights=return_attn)
                na, _ = ba(xa, xv)
                xv, xa = nv, na
            z = torch.cat([xv.mean(1), xa.mean(1)], -1)
        elif self.fusion == 'concat':
            z = torch.cat([self.ev(xv).mean(1), self.ea(xa).mean(1)], -1)
        elif self.fusion == 'video':
            z = self.ev(xv).mean(1)
        else:
            z = self.ea(xa).mean(1)
        z = self.clip_out(z)
        return (z, attn) if return_attn else z

    def forward(self, v, a, t, mask=None, modality_drop=0.0):
        """v,a: [B,L,T,768]; t: [B,L] relative time (s); mask: [B,L] True = padding."""
        B, L = v.shape[:2]
        z = self.encode_clips(v.flatten(0, 1), a.flatten(0, 1), modality_drop).view(B, L, -1)
        if self.temporal:
            z = self.temp(z + time_encoding(t, self.d), src_key_padding_mask=mask)
        z = self.norm(z)
        return self.head_play(z), self.head_imp(z).squeeze(-1)
