"""PyTorch mirror of hcrot's Recurloop model for GPU training.

The architecture, parameter names, and math match
``hcrot/layers/looped.py`` exactly, following the paper and the
authors' released inference code (reimplemented from the formulas,
not copied): gated RMS-rescaled feedback, official Dynamic HC
router parameterization, random core initial state with coupled
decay/injection, ``C`` readout through a two-stream coda, pre-norm
blocks with relu-squared MLP, interleaved RoPE, QK norm, and XSA
(our addition). Only the Linear weight layout differs (PyTorch
``nn.Linear`` stores ``(out, in)``, hcrot stores ``(in, out)``);
parameters stored in the official layout in both implementations
(``injection.B``, router dynamic projections) are not transposed.
``torch_impl/convert.py`` handles the mapping and a test verifies
logit/gradient equivalence between the two implementations.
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
    num_heads: int = 8
    prelude_layers: int = 2
    core_layers: int = 2
    coda_layers: int = 2
    hidden_dim: int = 4096
    core_iterations: int = 8
    backprop_iterations: int = 4
    feedback_strength: float = 0.3
    exclusive: bool = True
    rope_base: float = 50000.0
    norm_eps: float = 1e-5
    begin_token_id: int = 0
    end_token_id: int = 4
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> 'RecurloopConfig':
        known = {field for field in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in values.items() if k in known})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Run in fp32: under AMP the half input / float weight pair
        # blocks the fused kernel and warns on every call.
        return F.rms_norm(
            x.float(), (x.shape[-1],), self.weight, self.eps).to(x.dtype)


def apply_rope(x, base: float = 50000.0, start_pos: int = 0):
    """Interleaved (adjacent-pair) RoPE on (bsz, heads, seq, head_dim)."""
    head_dim = x.shape[-1]
    theta = base ** (-2 * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device) / head_dim)
    positions = torch.arange(
        start_pos, start_pos + x.shape[-2],
        dtype=torch.float32, device=x.device)
    angles = positions[:, None] * theta[None, :]
    cos = torch.repeat_interleave(angles.cos(), 2, dim=-1).to(x.dtype)
    sin = torch.repeat_interleave(angles.sin(), 2, dim=-1).to(x.dtype)
    pairs = x.reshape(x.shape[:-1] + (head_dim // 2, 2))
    rotated = torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1)
    rotated = rotated.reshape(x.shape)
    return x * cos + rotated * sin


class CausalSelfAttention(nn.Module):
    """Bias-free RoPE attention with QK norm and XSA."""

    def __init__(self, config: RecurloopConfig):
        super().__init__()
        dim = config.embed_dim
        if dim % config.num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.num_heads = config.num_heads
        self.head_dim = dim // config.num_heads
        self.exclusive = config.exclusive
        self.rope_base = config.rope_base
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        # Cached RoPE tables (rebuilt only when seq/dtype/device change).
        self.register_buffer('_rope_cos', torch.empty(0), persistent=False)
        self.register_buffer('_rope_sin', torch.empty(0), persistent=False)

    def _rope(self, x, seq, start_pos):
        cos = self._rope_cos
        if cos.shape[0] < start_pos + seq or cos.dtype != x.dtype \
                or cos.device != x.device:
            theta = self.rope_base ** (-2 * torch.arange(
                self.head_dim // 2, dtype=torch.float32,
                device=x.device) / self.head_dim)
            positions = torch.arange(
                start_pos + seq, dtype=torch.float32, device=x.device)
            angles = positions[:, None] * theta[None, :]
            self._rope_cos = torch.repeat_interleave(
                angles.cos(), 2, dim=-1).to(x.dtype)
            self._rope_sin = torch.repeat_interleave(
                angles.sin(), 2, dim=-1).to(x.dtype)
            cos = self._rope_cos
        return (cos[start_pos:start_pos + seq],
                self._rope_sin[start_pos:start_pos + seq])

    def _apply_rope(self, x, start_pos):
        cos, sin = self._rope(x, x.shape[-2], start_pos)
        pairs = x.reshape(x.shape[:-1] + (self.head_dim // 2, 2))
        rotated = torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1)
        return x * cos + rotated.reshape(x.shape) * sin

    def _split(self, x):
        bsz, seq, _ = x.shape
        return x.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)

    def _causal_mask(self, seq, start_pos, device):
        rows = torch.arange(start_pos, start_pos + seq, device=device)
        cols = torch.arange(seq, device=device)
        return torch.where(
            cols[None, :] <= rows[:, None], 0.0, float('-inf'))

    def forward(self, x, start_pos: int = 0):
        q = self._apply_rope(self._split(self.q_proj(x)), start_pos)
        k = self._apply_rope(self._split(self.k_proj(x)), start_pos)
        # Weightless QK RMSNorm after RoPE, as in the official code.
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        v = self._split(self.v_proj(x))
        # SDPA computes the same causal softmax attention; the value
        # vectors stay available for the XSA projection below. The
        # explicit scale matches hcrot (SDPA's default is 1/sqrt(E)).
        head_output = F.scaled_dot_product_attention(
            q, k, v, is_causal=(start_pos == 0),
            attn_mask=None if start_pos == 0 else self._causal_mask(
                x.shape[1], start_pos, x.device),
            scale=1.0 / math.sqrt(self.head_dim))
        if self.exclusive:
            coeff = (head_output * v).sum(-1, keepdim=True) / (
                (v * v).sum(-1, keepdim=True).clamp(min=1e-20))
            head_output = head_output - coeff * v
        bsz, _, seq, _ = head_output.shape
        merged = head_output.transpose(1, 2).reshape(bsz, seq, -1)
        return self.out_proj(merged)


class ReluSquaredMLP(nn.Module):
    """Official Recurloop MLP: proj(relu(fc(x))^2 * 0.5), no biases."""

    def __init__(self, config: RecurloopConfig):
        super().__init__()
        self.fc = nn.Linear(config.embed_dim, config.hidden_dim, bias=False)
        self.proj = nn.Linear(config.hidden_dim, config.embed_dim, bias=False)

    def forward(self, x):
        return self.proj(F.relu(self.fc(x)).square() * 0.5)


class StreamMixer(nn.Module):
    """Dynamic Hyper-Connections router; see hcrot mirror."""

    def __init__(self, embed_dim: int, eps: float = 1e-6):
        super().__init__()
        self.embed_dim = embed_dim
        self.layer_norm = nn.LayerNorm(embed_dim, eps=eps)
        static_alpha = torch.zeros(NUM_STREAMS, 3)
        static_alpha[:, 0] = 0.5
        static_alpha[0, 1] = 1.0
        static_alpha[1, 2] = 1.0
        self.static_alpha = nn.Parameter(static_alpha)
        self.static_beta = nn.Parameter(torch.ones(NUM_STREAMS))
        self.dynamic_alpha_fn = nn.Parameter(
            torch.randn(embed_dim, 3) * 0.01)
        self.dynamic_beta_fn = nn.Parameter(torch.randn(embed_dim) * 0.01)
        self.dynamic_alpha_scale = nn.Parameter(torch.full((1,), 0.01))
        self.dynamic_beta_scale = nn.Parameter(torch.full((1,), 0.01))

    def coefficients(self, h):
        # fp32 LayerNorm avoids the AMP dtype-mismatch slow path.
        z = F.layer_norm(
            h.float(), (self.embed_dim,),
            self.layer_norm.weight, self.layer_norm.bias,
            self.layer_norm.eps).to(h.dtype)
        a = self.static_alpha + self.dynamic_alpha_scale * torch.tanh(
            z @ self.dynamic_alpha_fn)
        b = self.static_beta + self.dynamic_beta_scale * torch.tanh(
            z @ self.dynamic_beta_fn)
        # Match the stream dtype: fp32 coefficients would promote
        # every routed stream tensor to fp32 under AMP.
        return a.to(h.dtype), b.to(h.dtype)

    def route(self, h):
        """Split streams into (sublayer input, residual, beta).

        Algebraically y = a^T h with a of shape (..., 2, 3), but
        written as multiply-adds over the two streams: the batched
        (3, 2) @ (2, D) matmul is a tiny-matrix kernel over the
        full (bsz, seq) grid and materializes a (..., 3, D) tensor.
        Returning the pieces also avoids stashing tensors on the
        module, which breaks torch.compile graph capture.
        """
        a, b = self.coefficients(h)
        h0, h1 = h[..., 0, :], h[..., 1, :]
        u = a[..., 0, 0, None] * h0 + a[..., 1, 0, None] * h1
        residual = torch.stack([
            a[..., 0, 1, None] * h0 + a[..., 1, 1, None] * h1,
            a[..., 0, 2, None] * h0 + a[..., 1, 2, None] * h1,
        ], dim=-2)
        return u, residual, b

    @staticmethod
    def combine(residual, beta, y):
        return residual + beta[..., :, None] * y[..., None, :]

    def forward_pre(self, h):
        # Compatibility wrapper; RecurBlock uses route()/combine()
        # directly so no tensors are stashed on the module.
        u, self._residual, self._cached_beta = self.route(h)
        return u

    def forward_post(self, h, y):
        return self.combine(self._residual, self._cached_beta, y)


class FeedbackGate(nn.Module):
    """g = sigmoid(G RMSNorm(e)); a = s(e) RMSNorm((U h_prev) * g).

    Weightless RMSNorms and a non-detached RMS scale, matching the
    official implementation and the hcrot manual backward.
    """

    def __init__(self, embed_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gate_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.feedback_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, e, prev_h, mask=None):
        gate = torch.sigmoid(self.gate_proj(
            F.rms_norm(e, (e.shape[-1],), eps=self.eps)))
        projected = self.feedback_proj(prev_h)
        normed = F.rms_norm(projected * gate, (e.shape[-1],), eps=self.eps)
        scale = torch.sqrt(
            e.float().pow(2).mean(-1, keepdim=True) + self.eps).to(e.dtype)
        a = scale * normed
        if mask is not None:
            a = a * mask.to(a.dtype)
        return a


class Injection(nn.Module):
    """Coupled decay/injection: x*exp(-dt*exp(A_log)) + dt*(p @ B^T)."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.dt_bias = nn.Parameter(torch.full(
            (embed_dim,), math.log(math.exp(0.1) - 1)))
        self.A_log = nn.Parameter(torch.zeros(embed_dim))
        self.B = nn.Parameter(torch.randn(embed_dim, embed_dim)
                              * math.sqrt(2 / (5 * embed_dim)))

    def prepare(self, p):
        """Injection term dt * (p @ B^T), constant across iterations.

        p is the same prelude output at every core iteration, so
        computing this (bsz, seq, 2, D) @ (D, D) matmul once per
        pass instead of core_iterations times removes 7 of 8 such
        GEMMs at T=8. Gradients accumulate identically.
        """
        dt = F.softplus(self.dt_bias).to(p.dtype)
        return dt * (p @ self.B.T)

    def forward(self, x, p=None, term=None):
        if term is None:
            term = self.prepare(p)
        dt = F.softplus(self.dt_bias)
        decay = torch.exp(-dt * torch.exp(self.A_log)).to(x.dtype)
        return x * decay + term.to(x.dtype)


class RecurBlock(nn.Module):
    """Pre-norm two-stream block with Dynamic HC routing."""

    def __init__(self, config: RecurloopConfig):
        super().__init__()
        dim = config.embed_dim
        self.norm1 = RMSNorm(dim, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(dim, eps=config.norm_eps)
        self.mlp = ReluSquaredMLP(config)
        self.mixer_attn = StreamMixer(dim)
        self.mixer_mlp = StreamMixer(dim)

    def forward(self, h):
        u, residual, beta = self.mixer_attn.route(h)
        y = self.attn(self.norm1(u))
        h = self.mixer_attn.combine(residual, beta, y)
        u, residual, beta = self.mixer_mlp.route(h)
        y = self.mlp(self.norm2(u))
        h = self.mixer_mlp.combine(residual, beta, y)
        return h


class Recurloop(nn.Module):
    """Recurloop + XSA, mirroring ``hcrot.layers.Recurloop``."""

    def __init__(self, config: Optional[RecurloopConfig] = None):
        super().__init__()
        self.config = config or RecurloopConfig()
        cfg = self.config
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.feedback = FeedbackGate(cfg.embed_dim, eps=cfg.norm_eps)
        self.prelude = nn.ModuleList(
            [RecurBlock(cfg) for _ in range(cfg.prelude_layers)])
        self.ln_prelude = RMSNorm(cfg.embed_dim, eps=cfg.norm_eps)
        self.core = nn.ModuleList(
            [RecurBlock(cfg) for _ in range(cfg.core_layers)])
        self.injection = Injection(cfg.embed_dim)
        self.readout = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.coda = nn.ModuleList(
            [RecurBlock(cfg) for _ in range(cfg.coda_layers)])
        self.ln_f = RMSNorm(cfg.embed_dim, eps=cfg.norm_eps)
        # Official embedding scale is 1.0.
        self.embedding_scale = 1.0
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
            if name.endswith('out_proj.weight') or \
                    name.endswith('mlp.proj.weight'):
                truncated(param, out_std)
            elif 'mixer' in name and ('dynamic_alpha_fn' in name
                                      or 'dynamic_beta_fn' in name):
                truncated(param, 0.01)
            elif 'mixer' in name:
                continue  # router identity start
            elif name in ('injection.dt_bias', 'injection.A_log'):
                continue
            elif 'norm' in name and name.endswith('.weight'):
                nn.init.ones_(param)
            elif name.endswith('.bias'):
                nn.init.zeros_(param)
            else:
                truncated(param, std)

    def _maybe_checkpoint(self, block, x):
        if self.config.gradient_checkpointing and self.training \
                and torch.is_grad_enabled():
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    @torch.compiler.disable
    def sample_initial_state(self, shape, generator=None, device=None):
        """One pass of core initial state, shape (bsz, seq, D)."""
        std = math.sqrt(2 / (5 * self.config.embed_dim))
        state = torch.empty(shape, device=device)
        with torch.no_grad():
            nn.init.trunc_normal_(
                state, mean=0.0, std=std, a=-3 * std, b=3 * std,
                generator=generator)
        return state

    @torch.compiler.disable
    def _initial_state_for_pass(self, shape, pass_index, update, rank,
                                initial_states, device):
        if initial_states is not None:
            if isinstance(initial_states, (list, tuple)):
                return initial_states[pass_index]
            return initial_states
        # Official seeding protocol: fresh state per update/pass/rank,
        # deterministic for a fixed update (evaluation).
        seed = 42 + 100003 * int(update) + 101 * int(rank) + 1009 * pass_index
        # Sample on the training device: CPU trunc_normal plus a
        # host-to-device copy of (bsz, seq, D) every pass was a
        # measurable stall. Same distribution and seed protocol;
        # the exact draws differ from the CPU generator.
        generator = torch.Generator(device=device).manual_seed(seed)
        return self.sample_initial_state(
            shape, generator=generator, device=device)

    def _boundary_mask(self, tokens):
        """Feedback multiplier (bsz, seq, 1): 0 at document boundaries."""
        cfg = self.config
        mask = torch.ones(
            tokens.shape + (1,), dtype=torch.float32, device=tokens.device)
        mask[:, 0] = 0.0
        if tokens.shape[1] > 1:
            boundary = (tokens[:, :-1] == cfg.end_token_id) | \
                (tokens[:, 1:] == cfg.begin_token_id)
            mask[:, 1:, 0] = torch.where(
                boundary, 0.0, 1.0).float()
        return mask

    def _run_pass(self, tokens, prev_h, feedback_mask, initial_state,
                  compute_logits=True):
        cfg = self.config
        e = self.token_embedding(tokens) * self.embedding_scale
        if torch.is_autocast_enabled():
            # Keep the residual streams in the AMP dtype. The
            # embedding output is fp32, and without this cast every
            # stream elementwise op (mixer routing, injection,
            # residual adds over (bsz, seq, 2, D)) runs in fp32.
            # Precision-only change under autocast; the fp32 path
            # used by the hcrot equivalence tests is untouched.
            e = e.to(torch.get_autocast_dtype('cuda'))
        if prev_h is None:
            # Pass 1 skips feedback entirely (second stream = e).
            a = torch.zeros_like(e)
        else:
            shifted = torch.cat(
                [torch.zeros_like(e[:, :1]), prev_h[:, :-1]], dim=1)
            a = self.feedback(e, shifted, mask=feedback_mask)
        streams = torch.stack(
            [e, e + cfg.feedback_strength * a], dim=2)
        x = streams
        for block in self.prelude:
            x = self._maybe_checkpoint(block, x)
        p = self.ln_prelude(x)
        injection_term = self.injection.prepare(p)
        # Core loop from the random initial state, replicated to both
        # streams; prelude information enters only via injection.
        h = torch.stack([initial_state, initial_state], dim=2)
        if torch.is_autocast_enabled():
            h = h.to(torch.get_autocast_dtype('cuda'))
        first_kept = max(0, cfg.core_iterations - cfg.backprop_iterations)
        for iteration in range(cfg.core_iterations):
            if iteration == first_kept and first_kept > 0:
                # Truncated backprop: detach the boundary state. The
                # injection path still carries gradients to Prelude.
                h = h.detach()
            h = self.injection(h, term=injection_term)
            for block in self.core:
                h = self._maybe_checkpoint(block, h)
        y = self.readout(h)
        for block in self.coda:
            y = self._maybe_checkpoint(block, y)
        final_hidden = self.ln_f(y.sum(dim=2))
        # Pass 1 only feeds its hidden state forward; skipping the
        # vocab head there saves a (bsz, seq, vocab) matmul and the
        # matching cross-entropy buffer every step.
        logits = final_hidden @ self.token_embedding.weight.T \
            if compute_logits else None
        return logits, final_hidden

    def forward(self,
                tokens,
                num_passes: int = 2,
                feedback_mask=None,
                return_all_passes: bool = False,
                update: int = 0,
                rank: int = 0,
                initial_states=None,
                first_pass_logits: bool = True):
        if num_passes < 1:
            raise ValueError('num_passes must be at least 1')
        if feedback_mask is None:
            feedback_mask = self._boundary_mask(tokens)
        shape = tuple(tokens.shape) + (self.config.embed_dim,)
        prev_h = None
        all_logits: List[torch.Tensor] = []
        logits = None
        for pass_index in range(num_passes):
            initial_state = self._initial_state_for_pass(
                shape, pass_index, update, rank, initial_states,
                tokens.device)
            logits, prev_h = self._run_pass(
                tokens, prev_h, feedback_mask, initial_state,
                compute_logits=first_pass_logits or pass_index > 0)
            all_logits.append(logits)
        if return_all_passes:
            return all_logits
        return logits

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens: int, num_passes: int = 2,
                 temperature: float = 0.0, eos_token_id: Optional[int] = None):
        """Greedy/sampled generation by full recompute (no KV cache).

        Core initial states are sampled once for the prompt and
        extended by one column per generated token.
        """
        was_training = self.training
        self.eval()
        try:
            shape = tuple(tokens.shape) + (self.config.embed_dim,)
            initial_states = [
                self.sample_initial_state(shape, device=tokens.device)
                for _ in range(num_passes)
            ]
            for _ in range(max_new_tokens):
                logits = self(tokens, num_passes=num_passes,
                              initial_states=initial_states)[:, -1]
                if temperature <= 0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                tokens = torch.cat([tokens, next_token], dim=1)
                column_shape = (tokens.shape[0], 1, self.config.embed_dim)
                initial_states = [
                    torch.cat([state, self.sample_initial_state(
                        column_shape, device=tokens.device)], dim=1)
                    for state in initial_states
                ]
                if eos_token_id is not None and tokens.shape[0] == 1 \
                        and int(next_token[0, 0]) == eos_token_id:
                    break
            return tokens
        finally:
            if was_training:
                self.train()
