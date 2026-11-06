"""KIVI quantization"""
import torch

from ..quant import quantize_entries
from .base import Policy


class KIVI(Policy):
    def __init__(self, bits=2, group=32, residual=128):
        super().__init__()
        self.bits, self.group, self.residual = bits, group, residual

    def _compress(self, cache):
        for lc in cache.layers:
            fp = torch.nonzero(lc.bits == 16).flatten()
            fp = fp[torch.argsort(lc.pos[fp])]
            cand = fp[: max(0, fp.numel() - self.residual)]
            m = (cand.numel() // self.group) * self.group
            if m:
                quantize_entries(lc, cand[:m], self.bits, self.group)

    def after_prefill(self, cache, model):
        self._compress(cache)

    def on_step(self, cache, model, step):
        if step % self.group == 0:
            self._compress(cache)
