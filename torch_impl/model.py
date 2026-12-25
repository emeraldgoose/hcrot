"""PyTorch mirror of hcrot's Recurloop model for GPU training.

The architecture, parameter names, and math match
``hcrot/layers/recurloop.py`` exactly; only the Linear weight layout
differs (PyTorch ``nn.Linear`` stores ``(out, in)``, hcrot stores
``(in, out)``). ``torch_impl/convert.py`` transposes on export and a
test verifies logit equivalence between the two implementations.
"""

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

NUM_STREAMS = 2


def passes_for_step(step: int) -> int:
    """Periodic multi-pass schedule: K=3 every eighth step, else K=2."""
    if step < 0:
        raise ValueError('step must be non-negative')
    return 3 if (step + 1) % 8 == 0 else 2


@dataclass
class RecurloopConfig:
    vocab_size: int = 16384
    embed_dim: int = 1024
    num_heads: int = 16
    prelude_layers: int = 2
    core_layers: int = 2
    coda_layers: int = 2
    hidden_dim: int = 2816
    core_iterations: int = 4
    backprop_iterations: int = 4
    feedback_strength: float = 0.3
    exclusive: bool = True
    rope_base: float = 50000.0
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> 'RecurloopConfig':
        known = {field for field in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in values.items() if k in known})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def apply_rope(x, base: float = 50000.0, start_pos: int = 0):
    """Half-split RoPE on (bsz, heads, seq, head_dim)."""
    head_dim = x.shape[-1]
    theta = base ** (-2 * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device) / head_dim)
    positions = torch.arange(
        start_pos, start_pos + x.shape[-2],
        dtype=torch.float32, device=x.device)
    angles = positions[:, None] * theta[None, :]
    cos = torch.cat([angles.cos()] * 2, dim=-1).to(x.dtype)
    sin = torch.cat([angles.sin()] * 2, dim=-1).to(x.dtype)
    half = head_dim // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class CausalSelfAttention(nn.Module):
    """RoPE attention with q/k biases and exclusive self attention."""

    def __init__(self, config: RecurloopConfig):
        super().__init__()
        dim = config.embed_dim
        if dim % config.num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.num_heads = config.num_heads
        self.head_dim = dim // config.num_heads
        self.exclusive = config.exclusive
        self.rope_base = config.rope_base
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _split(self, x):
        bsz, seq, _ = x.shape
        return x.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, start_pos: int = 0):
        q = apply_rope(self._split(self.q_proj(x)), self.rope_base, start_pos)
        k = apply_rope(self._split(self.k_proj(x)), self.rope_base, start_pos)
        v = self._split(self.v_proj(x))
        # Manual attention keeps the XSA projection exact and matches
        # the hcrot implementation; SDPA would hide the value vectors.
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        seq = x.shape[1]
        mask = torch.triu(
            torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float('-inf'))
        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        weights = weights.masked_fill(mask, 0.0)
        head_output = weights @ v
        if self.exclusive:
            coeff = (head_output * v).sum(-1, keepdim=True) / (
                (v * v).sum(-1, keepdim=True).clamp(min=1e-20))
            head_output = head_output - coeff * v
        bsz, _, seq, _ = head_output.shape
        merged = head_output.transpose(1, 2).reshape(bsz, seq, -1)
        return self.out_proj(merged)


class SwiGLU(nn.Module):
    def __init__(self, config: RecurloopConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.embed_dim, config.hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.embed_dim, config.hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.hidden_dim, config.embed_dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class StreamMixer(nn.Module):
    """Dynamic Hyper-Connections for two streams; see hcrot mirror."""

    def __init__(self, embed_dim: int, eps: float = 1e-6):
        super().__init__()
        self.embed_dim = embed_dim
        self.eps = eps
        coeff_dim = 8
        self.phi = nn.Linear(NUM_STREAMS * embed_dim, coeff_dim, bias=True)
        self.alpha = nn.Parameter(torch.full((coeff_dim,), 0.1))
        base = torch.zeros(coeff_dim)
        base[0:2] = 0.5
        base[2:4] = 1.0
        base[4] = 1.0
        base[7] = 1.0
        self.base = nn.Parameter(base)

    def coefficients(self, h):
        flat = h.reshape(h.shape[:-2] + (NUM_STREAMS * self.embed_dim,))
        normed = flat * torch.rsqrt(
            flat.float().pow(2).mean(-1, keepdim=True) + self.eps).to(flat.dtype)
        coeff = self.alpha * torch.tanh(self.phi(normed)) + self.base
        pre = coeff[..., 0:2]
        post = coeff[..., 2:4]
        res = coeff[..., 4:8].reshape(coeff.shape[:-1] + (2, 2))
        return pre, post, res

    def forward_pre(self, h):
        pre, _, _ = self.coefficients(h)
        return (pre[..., :, None] * h).sum(-2)

    def forward_post(self, h, y):
        _, post, res = self.coefficients(h)
        return res @ h + post[..., :, None] * y[..., None, :]


class FeedbackGate(nn.Module):
    """g = sigmoid(G RMSNorm(e)); a = s(e) RMSNorm((U h_prev) * g)."""

    def __init__(self, embed_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gate_norm = RMSNorm(embed_dim, eps)
        self.gate_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.feedback_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.feedback_norm = RMSNorm(embed_dim, eps)

    def forward(self, e, prev_h, mask=None):
        gate = torch.sigmoid(self.gate_proj(self.gate_norm(e)))
        projected = self.feedback_proj(prev_h)
        # Detached RMS scale, matching the hcrot manual backward.
        scale = torch.sqrt(
            e.detach().float().pow(2).mean(-1, keepdim=True) + self.eps
        ).to(e.dtype)
        a = scale * self.feedback_norm(projected * gate)
        if mask is not None:
            a = a * mask
        return a


class RecurBlock(nn.Module):
    """Two-stream sandwich block with Dynamic HC around sublayers."""

    def __init__(self, config: RecurloopConfig):
        super().__init__()
        dim = config.embed_dim
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(dim)
        self.norm3 = RMSNorm(dim)
        self.mlp = SwiGLU(config)
        self.norm4 = RMSNorm(dim)
        self.mixer_attn = StreamMixer(dim)
        self.mixer_mlp = StreamMixer(dim)

    def forward(self, h):
        u = self.mixer_attn.forward_pre(h)
        y = self.attn(self.norm1(u))
        h = self.norm2(self.mixer_attn.forward_post(h, y))
        u = self.mixer_mlp.forward_pre(h)
        y = self.mlp(self.norm3(u))
        h = self.norm4(self.mixer_mlp.forward_post(h, y))
        return h


class SandwichBlock(nn.Module):
    """Single-stream sandwich block used by the coda."""

    def __init__(self, config: RecurloopConfig):
        super().__init__()
        dim = config.embed_dim
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(dim)
        self.norm3 = RMSNorm(dim)
        self.mlp = SwiGLU(config)
        self.norm4 = RMSNorm(dim)

    def forward(self, x):
        x = self.norm2(x + self.attn(self.norm1(x)))
        x = self.norm4(x + self.mlp(self.norm3(x)))
        return x


class Recurloop(nn.Module):
    """Recurloop + XSA, mirroring ``hcrot.layers.Recurloop``."""

    def __init__(self, config: Optional[RecurloopConfig] = None):
        super().__init__()
        self.config = config or RecurloopConfig()
        cfg = self.config
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.feedback = FeedbackGate(cfg.embed_dim)
        self.prelude = nn.ModuleList(
            [RecurBlock(cfg) for _ in range(cfg.prelude_layers)])
        self.core = nn.ModuleList(
            [RecurBlock(cfg) for _ in range(cfg.core_layers)])
        self.injection = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.decay_raw = nn.Parameter(
            torch.full((NUM_STREAMS, cfg.embed_dim), -2.2))
        self.readout_mix = nn.Parameter(torch.zeros(NUM_STREAMS))
        self.coda = nn.ModuleList(
            [SandwichBlock(cfg) for _ in range(cfg.coda_layers)])
        self.ln_f = RMSNorm(cfg.embed_dim)
        self.embedding_scale = math.sqrt(cfg.embed_dim)
        self._reset_parameters()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _reset_parameters(self):
        cfg = self.config
        h = cfg.embed_dim
        effective_depth = (
            cfg.prelude_layers
            + cfg.core_iterations * cfg.core_layers
            + cfg.coda_layers)
        std = math.sqrt(2 / (5 * h))
        out_std = std / math.sqrt(2 * effective_depth)

        def truncated(param, scale):
            with torch.no_grad():
                nn.init.trunc_normal_(
                    param, mean=0.0, std=scale, a=-3 * scale, b=3 * scale)

        for name, param in self.named_parameters():
            if name.endswith('out_proj.weight') or name.endswith('down_proj.weight'):
                truncated(param, out_std)
            elif 'mixer' in name and name.endswith('phi.weight'):
                truncated(param, 0.01)
            elif 'mixer' in name:
                continue  # alpha/base identity start, phi bias stays
            elif name.endswith('.bias'):
                nn.init.zeros_(param)
            elif 'norm' in name or name == 'ln_f.weight':
                nn.init.ones_(param)
            elif name in ('decay_raw', 'readout_mix'):
                continue
            else:
                truncated(param, std)
        # Mixer phi biases start at zero.
        for module in self.modules():
            if isinstance(module, StreamMixer):
                nn.init.zeros_(module.phi.bias)

    def _maybe_checkpoint(self, block, x):
        if self.config.gradient_checkpointing and self.training \
                and torch.is_grad_enabled():
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def _run_pass(self, tokens, prev_h, feedback_mask):
        cfg = self.config
        e = self.token_embedding(tokens) * self.embedding_scale
        if prev_h is None:
            prev_h = torch.zeros_like(e)
        shifted = torch.cat(
            [torch.zeros_like(e[:, :1]), prev_h[:, :-1]], dim=1)
        a = self.feedback(e, shifted, mask=feedback_mask)
        streams = torch.stack(
            [e, e + cfg.feedback_strength * a], dim=2)
        x = streams
        for block in self.prelude:
            x = self._maybe_checkpoint(block, x)
        decay = torch.exp(-F.softplus(self.decay_raw))
        injected = self.injection(x)
        h = x
        first_kept = max(0, cfg.core_iterations - cfg.backprop_iterations)
        for iteration in range(cfg.core_iterations):
            if iteration == first_kept and first_kept > 0:
                # Truncated backprop: detach the boundary state. The
                # injection path still carries gradients to Prelude.
                h = h.detach()
            h = decay * h + injected
            for block in self.core:
                h = self._maybe_checkpoint(block, h)
        weights = torch.softmax(self.readout_mix, dim=0)
        combined = (weights[None, None, :, None] * h).sum(2)
        y = self.ln_f(combined)
        for block in self.coda:
            y = self._maybe_checkpoint(block, y)
        final_hidden = self.ln_f(y)
        logits = final_hidden @ self.token_embedding.weight.T
        return logits, final_hidden

    def forward(self,
                tokens,
                num_passes: int = 2,
                feedback_mask=None,
                return_all_passes: bool = False):
        if num_passes < 1:
            raise ValueError('num_passes must be at least 1')
        prev_h = None
        all_logits: List[torch.Tensor] = []
        logits = None
        for _ in range(num_passes):
            logits, prev_h = self._run_pass(tokens, prev_h, feedback_mask)
            all_logits.append(logits)
        if return_all_passes:
            return all_logits
        return logits

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens: int, num_passes: int = 2,
                 temperature: float = 0.0, eos_token_id: Optional[int] = None):
        """Greedy/sampled generation by full recompute (no KV cache)."""
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits = self(tokens, num_passes=num_passes)[:, -1]
                if temperature <= 0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                tokens = torch.cat([tokens, next_token], dim=1)
                if eos_token_id is not None and tokens.shape[0] == 1 \
                        and int(next_token[0, 0]) == eos_token_id:
                    break
            return tokens
        finally:
            if was_training:
                self.train()
