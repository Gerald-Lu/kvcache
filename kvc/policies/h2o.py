"""H2O eviction"""
import torch

from .base import Policy, budget_entries


class H2O(Policy):
    needs_scores = True

    def __init__(self, budget_ratio=0.2, recent_frac=0.5, interval=1):
        super().__init__()
        self.ratio, self.recent_frac, self.interval = budget_ratio, recent_frac, interval

    def _compress(self, cache):
        budget = budget_entries(cache, self.ratio)
        n_recent = int(budget * self.recent_frac)
        for lc in cache.layers:
            if lc.n <= budget:
                continue
            order = torch.argsort(lc.pos)
            recent = order[lc.n - n_recent:] if n_recent > 0 else order[:0]
            rest = order[: lc.n - n_recent]
            heavy = rest[torch.topk(lc.score.sum(0)[rest], budget - n_recent).indices]
            lc.index(torch.cat([heavy, recent]))

    def after_prefill(self, cache, model):
        self._compress(cache)

    def on_step(self, cache, model, step):
        if step % self.interval == 0:
            self._compress(cache)
