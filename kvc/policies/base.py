"""Cache policy interface"""
from __future__ import annotations


class Policy:
    needs_scores = False

    def __init__(self, **kwargs):
        if kwargs:
            raise TypeError(f"{type(self).__name__}: unknown policy_args {sorted(kwargs)}")

    def after_prefill(self, cache, model):
        pass

    def on_step(self, cache, model, step):
        pass


def budget_entries(cache, ratio):
    return max(1, int(ratio * cache.seen))
