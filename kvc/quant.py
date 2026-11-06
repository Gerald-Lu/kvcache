"""Simulated KIVI quantization"""
from __future__ import annotations

import torch


def fake_quantize(x, bits, group):
    # min max rounding per group
    m = x.shape[-1]
    pad = (-m) % group
    xf = x.float()
    if pad:
        xf = torch.cat([xf, xf[..., -1:].expand(*xf.shape[:-1], pad)], -1)
    xs = xf.view(*xf.shape[:-1], -1, group)
    mn = xs.amin(-1, keepdim=True)
    mx = xs.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = (mx - mn).clamp(min=1e-8) / qmax
    q = ((xs - mn) / scale).round().clamp(0, qmax)
    out = (q * scale + mn).view(*xf.shape[:-1], -1)[..., :m]
    return out.to(x.dtype)


def quant_overhead_per_token(n_kv, d, group, m_tokens):
    # scale and min per group
    n_tok_groups = -(-m_tokens // group)
    key_meta = n_kv * d * 2 * 2 * n_tok_groups / max(1, m_tokens)
    val_meta = n_kv * (-(-d // group)) * 2 * 2
    return key_meta + val_meta


def quantize_entries(lc, idx, bits, group):
    if idx.numel() == 0:
        return
    idx = idx[torch.argsort(lc.pos[idx])]
    lc.k[:, idx] = fake_quantize(lc.k[:, idx].transpose(1, 2), bits, group).transpose(1, 2)
    lc.v[:, idx] = fake_quantize(lc.v[:, idx], bits, group)
    lc.bits[idx] = bits
    lc.ovh[idx] = quant_overhead_per_token(lc.n_kv, lc.d, group, idx.numel())
