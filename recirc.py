"""Small Qwen3 forward with a hand-managed KV cache, so we can try recirculation
(Mozer et al., "Recirculation", arXiv:2608.17981) with different prefill schedules.

Our reading of the method (the paper is the reference, this is a re-implementation):
  * Each token (or block of tokens) is read twice.
  * Pass 1: the normal forward pass. Its output is the model's prediction (read-out).
  * Pass 2: the residual stream after `dst` layers is replaced by
        beta * z_dst + alpha * f(z_src),   f = rescale z_src to the L2 norm of z_dst,
    where z_src is the residual stream after `src` layers in pass 1 (same token).
    Layers dst..L-1 are run again from there. The keys and values kept in the cache for
    this token come from pass 2 (layers below dst are the same in both passes).
  * Later tokens attend to that recirculated cache, so a token's read-out sees the
    recirculated state of every earlier token. That is why prefill must be serial.
  * Blockwise: the same two passes run on a block of K tokens at once. Tokens in a block
    see earlier blocks' recirculated state but only each other's pass-1 state in pass 1.
    K = 1 is the serial method. alpha = 0 gives the plain model.

The cache is one preallocated buffer per layer. Slot i holds the token at position i.
`lo` sets the first slot a block may attend to, so a function can be read on its own
(as if cached separately) while sitting at its final position.
"""
import sys
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

MODEL_ID = "Qwen/Qwen3-0.6B"


def load(device="mps", mixed=True):
    """mixed=True (used for every result): the 28 layers in float32, the shared embedding /
    output matrix kept in its stored bfloat16. In bfloat16 throughout, the serial and parallel
    paths differed by ~0.03 nats on a short text, the size of the effects we look for; full
    float32 needs ~1 GB more memory. mixed=False loads plain bfloat16 (library parity test)."""
    import gc
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).eval()
    if not mixed:
        return tok, model.to(device)
    core = model.model
    core.embed_tokens.to(device)
    for lay in core.layers:
        lay.to(device=device, dtype=torch.float32)
        gc.collect()
    core.norm.to(device=device, dtype=torch.float32)
    core.rotary_emb.to(device)
    model.lm_head.to(device)
    gc.collect()
    return tok, model


class Cache:
    def __init__(self, eng, max_len):
        shape = (1, eng.n_kv, max_len, eng.hd)
        self.K = [torch.zeros(shape, device=eng.dev, dtype=eng.dtype) for _ in range(eng.L)]
        self.V = [torch.zeros(shape, device=eng.dev, dtype=eng.dtype) for _ in range(eng.L)]
        self.n = 0


class Engine:
    def __init__(self, model):
        self.m = model
        self.core = model.model
        self.layers = list(self.core.layers)
        self.L = len(self.layers)
        cfg = model.config
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.dev = self.core.norm.weight.device
        self.dtype = self.core.norm.weight.dtype
        self.counter = {"token_layer_steps": 0, "serial_steps": 0}

    def cache(self, max_len):
        return Cache(self, max_len)

    def _layer(self, i, h, cos, sin, cache, lo):
        """Layer i on the T new tokens h (1, T, D) sitting in slots n..n+T-1.
        Writes their K, V into the cache and attends to slots lo..n+T-1 (causal)."""
        lay = self.layers[i]
        att = lay.self_attn
        T = h.shape[1]
        n = cache.n
        x = lay.input_layernorm(h)
        q = att.q_norm(att.q_proj(x).view(1, T, -1, self.hd)).transpose(1, 2)
        k = att.k_norm(att.k_proj(x).view(1, T, -1, self.hd)).transpose(1, 2)
        v = att.v_proj(x).view(1, T, -1, self.hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        cache.K[i][:, :, n:n + T] = k
        cache.V[i][:, :, n:n + T] = v
        K = cache.K[i][:, :, lo:n + T]
        V = cache.V[i][:, :, lo:n + T]
        P = n - lo
        if T == 1:
            mask = None
        else:
            idx_q = torch.arange(T, device=h.device)[:, None] + P
            idx_k = torch.arange(P + T, device=h.device)[None, :]
            mask = idx_k <= idx_q
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=att.scaling, enable_gqa=True)
        o = att.o_proj(o.transpose(1, 2).reshape(1, T, -1))
        h = h + o
        h = h + lay.mlp(lay.post_attention_layernorm(h))
        self.counter["token_layer_steps"] += T
        return h

    def run(self, h, cache, lo=0, start=0, keep=()):
        """Run layers start..L-1 on new tokens at slots cache.n.. (does not commit them).
        Returns the final hidden state and the residual stream after each layer count in `keep`."""
        T = h.shape[1]
        pos = torch.arange(cache.n, cache.n + T, device=self.dev)[None, :]
        cos, sin = self.core.rotary_emb(h, pos)
        kept = {}
        if start in keep:
            kept[start] = h
        for i in range(start, self.L):
            h = self._layer(i, h, cos, sin, cache, lo)
            if (i + 1) in keep:
                kept[i + 1] = h
        self.counter["serial_steps"] += 1
        return h, kept

    def logits(self, h):
        W = self.m.lm_head.weight
        return F.linear(self.core.norm(h).to(W.dtype), W).float()

    def embed(self, ids):
        return self.core.embed_tokens(torch.as_tensor(ids, device=self.dev)[None, :]).to(self.dtype)

    # ----- prefill schedules; each reads `ids` into the next slots and commits them -----
    # With score=True they return the loss of each token in `ids` given the tokens before it
    # (len(ids) - 1 values); otherwise nothing is kept.
    def plain(self, ids, cache, lo=0, score=False):
        h, _ = self.run(self.embed(ids), cache, lo)
        cache.n += len(ids)
        if score:
            return nll(self.logits(h)[:, :-1], ids[1:])

    def recirc_block(self, ids, cache, src, dst, alpha, beta=1.0, lo=0, read_out=False):
        """Two-pass recirculation on one block (all its tokens in parallel). Returns pass-1 logits if asked."""
        h0 = self.embed(ids)
        h, kept = self.run(h0, cache, lo, keep=(src, dst))
        out = self.logits(h) if read_out else None
        if not (alpha == 0.0 and beta == 1.0):
            zs, zd = kept[src].float(), kept[dst].float()
            scale = zd.norm(dim=-1, keepdim=True) / zs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            mixed = (beta * zd + alpha * scale * zs).to(h0.dtype)
            self.run(mixed, cache, lo, start=dst)  # overwrites this block's K, V in layers >= dst
        cache.n += len(ids)
        return out

    def recirc_blocks(self, ids, cache, K, src, dst, alpha, beta=1.0, lo=0, score=False):
        """Blockwise recirculation over a span, K tokens at a time (K=1 is the serial method)."""
        losses = []
        for a in range(0, len(ids), K):
            blk = ids[a:a + K]
            lg = self.recirc_block(blk, cache, src, dst, alpha, beta, lo, read_out=score)
            nxt = ids[a + 1:a + K + 1]
            if score and len(nxt):
                losses.append(nll(lg[:, :len(nxt)], nxt))
        if score:
            return torch.cat(losses)


def nll(logits, ids_next):
    """Per-token next-token loss in nats. logits (1, T, V) predict ids_next (T,)."""
    t = torch.as_tensor(ids_next, device=logits.device)
    return F.cross_entropy(logits[0], t, reduction="none")
