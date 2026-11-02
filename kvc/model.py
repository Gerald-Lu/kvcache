"""Llama forward pass over our own KV cache"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .cache import KVCache


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Rope:
    def __init__(self, hf_model):
        re = hf_model.model.rotary_emb
        self.inv_freq = re.inv_freq.detach().float()
        self.scaling = float(getattr(re, "attention_scaling", 1.0))

    def rotate(self, x, pos, inverse=False):
        freqs = pos.float()[:, None] * self.inv_freq.to(pos.device)[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos() * self.scaling, emb.sin() * self.scaling
        if inverse:
            sin = -sin
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return x * cos + rotate_half(x) * sin


class KVModel:
    def __init__(self, hf_model, score_chunk=1024):
        self.m = hf_model
        cfg = hf_model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_heads
        self.group = self.n_heads // self.n_kv
        self.scale = 1.0 / math.sqrt(self.d)
        self.rope = Rope(hf_model)
        self.layers = hf_model.model.layers
        self.score_chunk = score_chunk
        p = next(hf_model.parameters())
        self.device, self.dtype = p.device, p.dtype

    def _qkv(self, layer, x, pos):
        n = x.shape[1]
        h = layer.input_layernorm(x)
        att = layer.self_attn
        q = att.q_proj(h).view(n, self.n_heads, self.d).transpose(0, 1)
        k = att.k_proj(h).view(n, self.n_kv, self.d).transpose(0, 1)
        v = att.v_proj(h).view(n, self.n_kv, self.d).transpose(0, 1)
        return self.rope.rotate(q, pos), self.rope.rotate(k, pos), v

    def _finish_layer(self, layer, x, o):
        n = o.shape[1]
        o = o.transpose(0, 1).reshape(1, n, self.n_heads * self.d)
        x = x + layer.self_attn.o_proj(o)
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def _logits(self, x):
        return self.m.lm_head(self.m.model.norm(x[:, -1:])).float()[0, -1]

    def _prefill_scores(self, q, k):
        # H2O score from prompt queries
        H, n, _ = q.shape
        kk = k.repeat_interleave(self.group, 0)
        out = torch.zeros(H, n, dtype=torch.float32, device=q.device)
        cols = torch.arange(n, device=q.device)
        for s in range(0, n, self.score_chunk):
            e = min(n, s + self.score_chunk)
            logits = torch.matmul(q[:, s:e], kk.transpose(1, 2)).float() * self.scale
            rows = torch.arange(s, e, device=q.device)
            logits.masked_fill_(cols[None, None, :] > rows[None, :, None], float("-inf"))
            out += logits.softmax(-1).sum(1)
        return out.view(self.n_kv, self.group, n).sum(1)

    @torch.no_grad()
    def prefill(self, input_ids, cache, want_scores=False, capture_layers=()):
        n = input_ids.shape[1]
        pos = torch.arange(n, device=self.device, dtype=torch.float32)
        x = self.m.model.embed_tokens(input_ids)
        captured = {}
        for li, layer in enumerate(self.layers):
            if li in capture_layers:
                captured[li] = x[0].detach().clone()
            q, k, v = self._qkv(layer, x, pos)
            kk = k.repeat_interleave(self.group, 0)
            vv = v.repeat_interleave(self.group, 0)
            o = F.scaled_dot_product_attention(q[None], kk[None], vv[None], is_causal=True)[0]
            del kk, vv
            scores = self._prefill_scores(q, k) if want_scores else None
            cache.layers[li].init(k, v, pos, scores)
            x = self._finish_layer(layer, x, o)
        cache.seen = n
        return self._logits(x), captured

    @torch.no_grad()
    def decode_step(self, token_id, cache, track_attention=False, capture_layers=()):
        pos = torch.tensor([float(cache.seen)], device=self.device)
        x = self.m.model.embed_tokens(torch.tensor([[token_id]], device=self.device))
        for li, layer in enumerate(self.layers):
            if li in capture_layers:
                cache.last_hidden[li] = x[0].detach()
            q, k, v = self._qkv(layer, x, pos)
            lc = cache.layers[li]
            lc.append(k, v, pos)
            qg = q.view(self.n_kv, self.group, 1, self.d)
            logits = torch.matmul(qg, lc.k.transpose(1, 2)[:, None]).float() * self.scale
            p = (logits + lc.bias).softmax(-1)
            o = torch.matmul(p.to(lc.v.dtype), lc.v[:, None]).view(self.n_heads, 1, self.d)
            if track_attention:
                pa = p.sum((1, 2))
                lc.score += pa
                lc.future += pa
            x = self._finish_layer(layer, x, o)
        cache.seen += 1
        return self._logits(x)

    @torch.no_grad()
    def generate(self, input_ids, policy, max_new_tokens, stop_ids=(), capture_layers=()):
        cache = KVCache(self.n_layers, self.n_kv, self.d, self.dtype, self.device)
        pol_layers = tuple(getattr(policy, "capture_layers", ()))
        capture_layers = tuple(set(capture_layers) | set(pol_layers))
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        logits, captured = self.prefill(input_ids, cache, want_scores=policy.needs_scores,
                                        capture_layers=capture_layers)
        cache.captured = captured
        sync()
        t1 = time.perf_counter()
        policy.after_prefill(cache, self)
        prompt_ratio = cache.kv_ratio()
        sync()
        t2 = time.perf_counter()
        out = []
        tok = int(logits.argmax())
        for step in range(max_new_tokens):
            out.append(tok)
            if tok in stop_ids or step == max_new_tokens - 1:
                break
            logits = self.decode_step(tok, cache, track_attention=policy.needs_scores,
                                      capture_layers=pol_layers)
            policy.on_step(cache, self, step + 1)
            tok = int(logits.argmax())
        sync()
        t3 = time.perf_counter()
        return {
            "tokens": out,
            "cache": cache,
            "captured": captured,
            "prefill_s": t1 - t0,
            "compress_s": t2 - t1,
            "decode_ms_per_tok": 1000 * (t3 - t2) / max(1, len(out) - 1),
            "kv_ratio_after_prefill": prompt_ratio,
            "kv_ratio_final": cache.kv_ratio(),
            "kv_entries_final": cache.layers[0].n,
        }
