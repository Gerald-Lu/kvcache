"""StreamingLLM eviction"""
import torch

from .base import Policy, budget_entries


class StreamingLLM(Policy):
    def __init__(self, budget_ratio=0.2, sinks=4, interval=1):
        super().__init__()
        self.ratio, self.sinks, self.interval = budget_ratio, sinks, interval

    def _compress(self, cache):
        budget = budget_entries(cache, self.ratio)
        for lc in cache.layers:
            if lc.n <= budget:
                continue
            order = torch.argsort(lc.pos)
            s = min(self.sinks, budget)
            lc.index(torch.cat([order[:s], order[lc.n - (budget - s):]]))

    def after_prefill(self, cache, model):
        self._compress(cache)

    def on_step(self, cache, model, step):
        if step % self.interval == 0:
            self._compress(cache)
