"""Our tiered cache"""
from __future__ import annotations

import torch

from ..quant import quant_overhead_per_token, quantize_entries
from .base import Policy

_ROUTERS = {}


class Tiered(Policy):
    needs_scores = True

    def __init__(self, budget_ratio=0.2, sinks=4, recent=128, quant_share=0.5, quant_bits=4,
                 group=32, num_slots=16, merge=True, log_bias=True, interval=64, score="h2o",
                 router_path=None):
        super().__init__()
        assert score in ("h2o", "router"), score
        self.router = None
        if score == "router":
            from ..router import Router
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.router = _ROUTERS.get(router_path) or Router.load(router_path, dev)
            _ROUTERS[router_path] = self.router
            self.capture_layers = (self.router.layer,)
            self.needs_scores = False
        self.ratio, self.sinks, self.recent = budget_ratio, sinks, recent
        self.quant_share, self.bits, self.group = quant_share, quant_bits, group
        self.B, self.merge, self.log_bias = num_slots, merge, log_bias
        self.interval = interval
        self.prompt_len = None

    def _set_router_scores(self, cache, hidden, pos, start):
        rel = (pos / self.prompt_len).clamp(max=1.0)
        s = self.router.score(hidden, rel)
        for li, lc in enumerate(cache.layers):
            lc.score[:, start:] = s[:, li].to(lc.score.device)[None] / lc.n_kv

    def _bin(self, pos):
        b = torch.floor(pos / self.prompt_len * self.B).long()
        return b.clamp_(0, self.B - 1)

    def _compress(self, cache, model):
        tb = cache.token_bytes_fp16
        budget_bytes = self.ratio * cache.seen * tb
        q_bytes = tb * self.bits / 16 + quant_overhead_per_token(
            cache.n_kv, cache.d, self.group, 10 ** 6)
        for lc in cache.layers:
            is_slot = lc.slot >= 0
            normal = torch.nonzero(~is_slot).flatten()
            order = normal[torch.argsort(lc.pos[normal])]
            n_norm = order.numel()
            s = min(self.sinks, n_norm)
            r = min(self.recent, n_norm - s)
            protected = torch.cat([order[:s], order[n_norm - r:]])
            cand = order[s:n_norm - r]
            if cand.numel() == 0:
                continue

            # reserve sinks recent and slots then split rest by bytes
            entry_bytes = lc.bits.float() / 16 * tb + lc.ovh
            used = entry_bytes[protected].sum() + entry_bytes[is_slot].sum()
            n_new_slots = (self.B - int(is_slot.sum())) if self.merge else 0
            R = max(0.0, budget_bytes - float(used) - n_new_slots * tb)
            n_anchor = int((1 - self.quant_share) * R // tb)
            n_quant = int(self.quant_share * R // q_bytes) // self.group * self.group
            if n_anchor + n_quant >= cand.numel():
                n_quant = max(0, cand.numel() - n_anchor)

            ranked = cand[torch.argsort(lc.score.sum(0)[cand], descending=True)]
            anchors = ranked[:n_anchor]
            qtier = ranked[n_anchor:n_anchor + n_quant]
            evict = ranked[n_anchor + n_quant:]
            quantize_entries(lc, qtier[lc.bits[qtier] == 16], self.bits, self.group)
            if evict.numel() == 0:
                continue
            keep = torch.cat([protected, anchors, qtier])
            if self.merge:
                self._merge(lc, model, evict, keep, is_slot)
            else:
                lc.index(keep)

    def _merge(self, lc, model, evict, keep, is_slot):
        # region average with keys merged before RoPE
        old = torch.nonzero(is_slot).flatten()
        src = torch.cat([evict, old])
        bins = torch.cat([self._bin(lc.pos[evict]), lc.slot[old]])
        w = lc.count[src]
        k_pre = model.rope.rotate(lc.k[:, src].float(), lc.pos[src], inverse=True)
        v = lc.v[:, src].float()
        H, B, d = lc.n_kv, self.B, lc.d
        dev = lc.pos.device
        ksum = torch.zeros(H, B, d, device=dev).index_add_(1, bins, k_pre * w[None, :, None])
        vsum = torch.zeros(H, B, d, device=dev).index_add_(1, bins, v * w[None, :, None])
        wsum = torch.zeros(B, device=dev).index_add_(0, bins, w)
        psum = torch.zeros(B, device=dev).index_add_(0, bins, lc.pos[src] * w)
        ssum = torch.zeros(H, B, device=dev).index_add_(1, bins, lc.score[:, src])
        live = torch.nonzero(wsum > 0).flatten()
        wl = wsum[live]
        pos = psum[live] / wl
        k_new = model.rope.rotate(ksum[:, live] / wl[None, :, None], pos)
        v_new = vsum[:, live] / wl[None, :, None]
        bias = torch.log(wl) if self.log_bias else torch.zeros_like(wl)
        lc.index(keep)
        lc.extend(k_new, v_new, pos, bias, wl, live, ssum[:, live])

    def after_prefill(self, cache, model):
        self.prompt_len = float(cache.seen)
        if self.router is not None:
            pos = torch.arange(cache.seen, device=model.device, dtype=torch.float32)
            self._set_router_scores(cache, cache.captured[self.router.layer], pos, 0)
        self._compress(cache, model)

    def on_step(self, cache, model, step):
        if self.router is not None:
            pos = cache.layers[0].pos[-1:]
            self._set_router_scores(cache, cache.last_hidden[self.router.layer], pos, -1)
        if step % self.interval == 0:
            self._compress(cache, model)
