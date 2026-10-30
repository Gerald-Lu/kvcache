"""Per layer KV cache and memory accounting"""
from __future__ import annotations

import torch


class LayerCache:
    def __init__(self, n_kv, d, dtype, device):
        self.n_kv, self.d, self.dtype, self.device = n_kv, d, dtype, device
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=device)
        self.k = z(n_kv, 0, d, dt=dtype)
        self.v = z(n_kv, 0, d, dt=dtype)
        self.pos = z(0)
        self.bias = z(0)  # slot logit bias
        self.bits = z(0, dt=torch.int16)
        self.ovh = z(0)  # quant metadata bytes
        self.count = z(0)  # tokens merged per entry
        self.slot = z(0, dt=torch.long)
        self.score = z(n_kv, 0)  # accumulated attention
        self.future = z(n_kv, 0)  # attention from generated tokens

    @property
    def n(self):
        return self.k.shape[1]

    def init(self, k, v, pos, scores=None):
        n = k.shape[1]
        dev = self.device
        self.k, self.v, self.pos = k.contiguous(), v.contiguous(), pos.float().clone()
        self.bias = torch.zeros(n, device=dev)
        self.bits = torch.full((n,), 16, dtype=torch.int16, device=dev)
        self.ovh = torch.zeros(n, device=dev)
        self.count = torch.ones(n, device=dev)
        self.slot = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.score = scores.float() if scores is not None else torch.zeros(self.n_kv, n, device=dev)
        self.future = torch.zeros(self.n_kv, n, device=dev)

    def append(self, k, v, pos):
        dev = self.device
        self.extend(k, v, pos, torch.zeros(1, device=dev), torch.ones(1, device=dev),
                    torch.full((1,), -1, device=dev), torch.zeros(self.n_kv, 1, device=dev))

    def extend(self, k, v, pos, bias, count, slot, score):
        m = k.shape[1]
        dev = self.device
        self.k = torch.cat([self.k, k.to(self.dtype)], 1)
        self.v = torch.cat([self.v, v.to(self.dtype)], 1)
        self.pos = torch.cat([self.pos, pos.float()])
        self.bias = torch.cat([self.bias, bias.float()])
        self.bits = torch.cat([self.bits, torch.full((m,), 16, dtype=torch.int16, device=dev)])
        self.ovh = torch.cat([self.ovh, torch.zeros(m, device=dev)])
        self.count = torch.cat([self.count, count.float()])
        self.slot = torch.cat([self.slot, slot.long()])
        self.score = torch.cat([self.score, score.float()], 1)
        self.future = torch.cat([self.future, torch.zeros(self.n_kv, m, device=dev)], 1)

    def index(self, idx):
        idx = idx[torch.argsort(self.pos[idx])]
        self.k, self.v = self.k[:, idx].contiguous(), self.v[:, idx].contiguous()
        for name in ("pos", "bias", "bits", "ovh", "count", "slot"):
            setattr(self, name, getattr(self, name)[idx])
        self.score, self.future = self.score[:, idx], self.future[:, idx]

    def bytes(self):
        fp16_entry = 2 * self.n_kv * self.d * 2
        return float((self.bits.float() / 16 * fp16_entry).sum() + self.ovh.sum())


class KVCache:
    def __init__(self, n_layers, n_kv, d, dtype, device):
        self.layers = [LayerCache(n_kv, d, dtype, device) for _ in range(n_layers)]
        self.n_kv, self.d = n_kv, d
        self.seen = 0
        self.captured = {}
        self.last_hidden = {}

    @property
    def token_bytes_fp16(self):
        return 2 * self.n_kv * self.d * 2

    def kv_ratio(self):
        full = len(self.layers) * self.seen * self.token_bytes_fp16
        return sum(lc.bytes() for lc in self.layers) / max(1.0, full)
