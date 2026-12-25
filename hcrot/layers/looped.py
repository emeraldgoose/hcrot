"""Looped transformers: Huginn and Recurloop with XSA.

This module holds both recurrent-depth models so the shared pieces
(causal self attention with exclusive self attention, sandwich
blocks) exist exactly once:

* ``Huginn`` loops a shared Core over depth within each token
  (prelude-core-coda, Geiping et al., arXiv:2502.05171).
* ``Recurloop`` adds a horizontal cross-token loop on the same
  backbone (Feng et al., arXiv:2612.03907): the final hidden state
  at position ``t - 1`` is fed back into position ``t`` through a
  gated, RMS-rescaled projection, the input is kept as two
  asymmetric streams ``[e, e + 0.3 a]``, Dynamic Hyper-Connections
  mix the streams around every attention and MLP sublayer of the
  Prelude and Core, and training uses a periodic multi-pass
  schedule (seven K=2 steps and one K=3 step, loss from pass 2
  onward, backpropagation truncated to the last four Core
  iterations).

The Dynamic HC coefficient generator follows the Hyper-Connections
form ``H' = H_res H + H_post^T F(H_pre H)`` with input-dependent
coefficients ``alpha * tanh(Phi RMSNorm(flatten(H))) + base``. The
official Recurloop code was not copied; where the paper does not pin
down a detail (readout mixing, injection projection, sandwich norms
after HC mixing), this implementation makes one explicit choice and
the PyTorch mirror in ``torch_impl`` uses exactly the same choice, so
the two implementations are equivalent even where they may differ
from the paper. Deviations are listed in ``docs/recurloop.md``.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as _host_np
from numpy.typing import NDArray

from hcrot.backend import np
from hcrot.utils import masked_fill

from .layer import Embedding, Linear
from .mlp import SwiGLU
from .module import Module, ModuleList, Parameter
from .norm import RMSNorm
from .rope import RotaryEmbedding


class CausalSelfAttention(Module):
    """Causal self-attention with RoPE, as used in Huginn.

    Only the query and key projections have biases; the value and
    output projections do not. RoPE is applied to queries and keys
    after splitting into heads. There is no dropout, which keeps the
    recurrent core deterministic under recompute-based backprop.

    With ``exclusive=True`` (default) this is exclusive self
    attention (XSA, Zhai 2026): each head output has its component
    along the token's own value vector removed,
    ``z = y - <y, v> / ||v||^2 * v``, so attention carries only
    contextual information orthogonal to the self value.
    """

    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 exclusive: bool = True
        ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError('head_dim must be even for RoPE')

        self.q_proj = Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = Linear(embed_dim, embed_dim, bias=False)
        # Start from zero query/key biases, as in the original Huginn.
        self.q_proj.bias = Parameter(np.zeros((1, embed_dim)))
        self.k_proj.bias = Parameter(np.zeros((1, embed_dim)))

        self.exclusive = exclusive
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)
        self.scale = 1 / math.sqrt(self.head_dim)

        self.q = None
        self.k = None
        self.v = None
        self.attn_weight = None
        self._last_start_pos = 0

    def _split_heads(self, x: NDArray) -> NDArray:
        # (bsz, seq, embed_dim) -> (bsz, num_heads, seq, head_dim)
        bsz, seq, _ = x.shape
        return x.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, x: NDArray) -> NDArray:
        # (bsz, num_heads, seq, head_dim) -> (bsz, seq, embed_dim)
        bsz, _, seq, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(bsz, seq, self.embed_dim)

    def forward(self,
                x: NDArray,
                start_pos: int = 0,
                attn_mask: Optional[NDArray] = None
        ) -> NDArray:
        # x: (bsz, seq, embed_dim). start_pos shifts the RoPE positions
        # of both queries and keys; without a KV cache the causal mask
        # only depends on relative positions.
        bsz, seq, _ = x.shape
        self._last_start_pos = start_pos

        self.q = self.rope(self._split_heads(self.q_proj(x)), start_pos=start_pos)
        self.k = self.rope(self._split_heads(self.k_proj(x)), start_pos=start_pos)
        self.v = self._split_heads(self.v_proj(x))

        scores = (self.q @ self.k.swapaxes(-1, -2)) * self.scale
        causal_mask = np.triu(np.ones((seq, seq), dtype=np.bool_), k=1)
        mask = causal_mask
        if attn_mask is not None:
            mask = np.logical_or(
                np.broadcast_to(causal_mask, scores.shape),
                np.broadcast_to(attn_mask, scores.shape),
            )
        scores = masked_fill(scores, mask, float('-inf'))
        # Softmax without an epsilon term: the shared Softmax module adds
        # eps to every entry, which would leak a tiny weight onto masked
        # (future) positions and break exact causality.
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        exp_scores = masked_fill(exp_scores, mask, 0.0)
        self.attn_weight = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

        head_output = self.attn_weight @ self.v
        if self.exclusive:
            # Remove the component along each token's own value vector.
            coeff = np.sum(head_output * self.v, axis=-1, keepdims=True) / np.maximum(
                np.sum(self.v * self.v, axis=-1, keepdims=True), 1e-20)
            head_output = head_output - coeff * self.v
        attn_output = self._merge_heads(head_output)
        return self.out_proj(attn_output)

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dw, db = {}, {}

        d_attn_output, out_dw, _ = self.out_proj.backward(dz)
        dw['out_proj.weight'] = out_dw
        d_attn = self._split_heads(d_attn_output)

        d_v_xsa = 0
        if self.exclusive:
            # z = y - a v with a = <y, v> / ||v||^2. Given dz:
            #   dy = dz - <dz, v> v / ||v||^2
            #   dv = -a dz - <dz, v> (y - 2 a v) / ||v||^2
            y = self.attn_weight @ self.v
            v_sq = np.maximum(
                np.sum(self.v * self.v, axis=-1, keepdims=True), 1e-20)
            a = np.sum(y * self.v, axis=-1, keepdims=True) / v_sq
            dz_v = np.sum(d_attn * self.v, axis=-1, keepdims=True)
            d_v_xsa = -a * d_attn - dz_v * (y - 2 * a * self.v) / v_sq
            d_attn = d_attn - dz_v * self.v / v_sq

        # attn_output = attn_weight @ v
        d_attn_weight = d_attn @ self.v.swapaxes(-1, -2)
        d_v = self.attn_weight.swapaxes(-1, -2) @ d_attn + d_v_xsa

        # Softmax Jacobian-vector product. Masked positions have weight
        # exactly 0, so their gradient is zero as well.
        d_scores = self.attn_weight * (
            d_attn_weight
            - np.sum(self.attn_weight * d_attn_weight, axis=-1, keepdims=True)
        ) * self.scale
        d_q = d_scores @ self.k
        d_k = d_scores.swapaxes(-1, -2) @ self.q

        # RoPE backward is the inverse rotation.
        d_q = self.rope.backward(d_q, start_pos=self._last_start_pos)
        d_k = self.rope.backward(d_k, start_pos=self._last_start_pos)

        dx_q, q_dw, q_db = self.q_proj.backward(self._merge_heads(d_q))
        dw['q_proj.weight'], db['q_proj.bias'] = q_dw, q_db
        dx_k, k_dw, k_db = self.k_proj.backward(self._merge_heads(d_k))
        dw['k_proj.weight'], db['k_proj.bias'] = k_dw, k_db
        dx_v, v_dw, _ = self.v_proj.backward(self._merge_heads(d_v))
        dw['v_proj.weight'] = v_dw

        return dx_q + dx_k + dx_v, dw, db

    def extra_repr(self) -> str:
        return 'embed_dim={}, num_heads={}, head_dim={}'.format(
            self.embed_dim, self.num_heads, self.head_dim
        )


class SandwichBlock(Module):
    """One Huginn transformer layer with sandwich norm.

        x_hat = n2(x + Attn(n1(x)))
        out   = n4(x_hat + MLP(n3(x_hat)))

    The residual stream is renormalized after every sub-layer, which
    keeps its scale bounded when the block is applied recurrently.
    """

    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 hidden_dim: Optional[int] = None,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 exclusive: bool = True
        ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.norm1 = RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(
            embed_dim, num_heads, max_seq_len=max_seq_len, rope_base=rope_base,
            exclusive=exclusive)
        self.norm2 = RMSNorm(embed_dim)
        self.norm3 = RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, hidden_dim=hidden_dim)
        self.norm4 = RMSNorm(embed_dim)

    def forward(self, x: NDArray, start_pos: int = 0) -> NDArray:
        # x: (bsz, seq, embed_dim)
        x = self.norm2(x + self.attn(self.norm1(x), start_pos=start_pos))
        x = self.norm4(x + self.mlp(self.norm3(x)))
        return x

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dw, db = {}, {}

        # out = norm4(x_hat + mlp(norm3(x_hat)))
        d_residual, norm4_dw, _ = self.norm4.backward(dz)
        dw['norm4.weight'] = norm4_dw

        d_mlp_in, mlp_dw, _ = self.mlp.backward(d_residual)
        for key, value in mlp_dw.items():
            dw[f'mlp.{key}'] = value
        d_x_hat_mlp, norm3_dw, _ = self.norm3.backward(d_mlp_in)
        dw['norm3.weight'] = norm3_dw
        d_x_hat = d_residual + d_x_hat_mlp

        # x_hat = norm2(x + attn(norm1(x)))
        d_residual, norm2_dw, _ = self.norm2.backward(d_x_hat)
        dw['norm2.weight'] = norm2_dw

        d_attn_in, attn_dw, attn_db = self.attn.backward(d_residual)
        for key, value in attn_dw.items():
            dw[f'attn.{key}'] = value
        for key, value in attn_db.items():
            db[f'attn.{key}'] = value
        d_x_attn, norm1_dw, _ = self.norm1.backward(d_attn_in)
        dw['norm1.weight'] = norm1_dw

        return d_residual + d_x_attn, dw, db

    def extra_repr(self) -> str:
        return 'embed_dim={}, num_heads={}'.format(self.embed_dim, self.num_heads)


def _add_grads(target: Dict[str, NDArray], prefix: str, grads: Dict[str, NDArray]) -> None:
    """Accumulate ``grads`` into ``target`` under ``prefix``."""
    for key, value in grads.items():
        name = f'{prefix}.{key}' if prefix else key
        if name in target:
            target[name] = target[name] + value
        else:
            target[name] = value


class Huginn(Module):
    """Recurrent-depth language model (Geiping et al., 2025).

        e = P(x)                      prelude: embed + sandwich blocks
        s_0 ~ N(0, sigma_s^2 I)       random initial state
        s_i = R(e, s_{i-1})           shared core, iterated r times
        logits = C(s_r) @ E^T         coda + tied embedding head

    The core starts each iteration with an adapter on ``[s_{i-1}; e]``
    so the input is re-injected at every step. The final RMSNorm
    (``ln_f``) is shared: it rescales the recurrent state before the
    coda and again before the head, as in the original implementation.

    Backward uses recompute (checkpointing) over the core: forward
    keeps only the last ``backprop_iterations + 1`` states, and each
    core step is re-run during backward to restore the per-layer
    caches that repeated calls would otherwise overwrite. Gradients
    flow through only the last ``backprop_iterations`` iterations
    (truncated backpropagation); the prelude still receives gradients
    through the input injection in those iterations.

    Defaults are the reduced shape proposed for hcrot: (1, 2, 1)
    layers at embed_dim 512. The original model is (2, 4, 2) at 5280.
    """

    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 512,
                 num_heads: int = 8,
                 prelude_layers: int = 1,
                 core_layers: int = 2,
                 coda_layers: int = 1,
                 hidden_dim: Optional[int] = None,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 mean_iterations: int = 4,
                 backprop_iterations: int = 8,
                 exclusive: bool = True
        ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.prelude_layers = prelude_layers
        self.core_layers = core_layers
        self.coda_layers = coda_layers
        self.mean_iterations = mean_iterations
        self.backprop_iterations = backprop_iterations
        self.embedding_scale = math.sqrt(embed_dim)

        def make_blocks(count: int) -> ModuleList:
            return ModuleList([
                SandwichBlock(embed_dim, num_heads, hidden_dim=hidden_dim,
                              max_seq_len=max_seq_len, rope_base=rope_base,
                              exclusive=exclusive)
                for _ in range(count)
            ])

        self.token_embedding = Embedding(vocab_size, embed_dim)
        self.prelude = make_blocks(prelude_layers)
        self.adapter = Linear(2 * embed_dim, embed_dim, bias=False)
        self.core = make_blocks(core_layers)
        self.coda = make_blocks(coda_layers)
        self.ln_f = RMSNorm(embed_dim)

        self._reset_parameters()

        # Forward caches for backward.
        self._e = None
        self._core_snapshots = []
        self._ln_f_snapshot = None
        self._states: List[NDArray] = []
        self._num_iterations = 0
        self._final_hidden = None
        self._start_pos = 0

    # ------------------------------------------------------------------
    # Initialization (Takase et al., as used by Huginn)
    # ------------------------------------------------------------------

    def _truncated_normal(self, shape: Tuple[int, ...], std: float) -> NDArray:
        values = np.random.normal(0.0, std, size=shape)
        return np.clip(values, -3 * std, 3 * std)

    def _reset_parameters(self) -> None:
        h = self.embed_dim
        effective_depth = (
            self.prelude_layers
            + self.mean_iterations * self.core_layers
            + self.coda_layers
        )
        std = math.sqrt(2 / (5 * h))
        out_std = std / math.sqrt(2 * effective_depth)

        self.token_embedding.weight = Parameter(
            self._truncated_normal(tuple(self.token_embedding.weight.shape), std))
        self.adapter.weight = Parameter(
            self._truncated_normal(tuple(self.adapter.weight.shape), std))

        for blocks in (self.prelude, self.core, self.coda):
            for block in blocks:
                for name, param in list(block.named_parameters()):
                    if name.endswith('out_proj.weight') or name.endswith('down_proj.weight'):
                        value = self._truncated_normal(tuple(param.shape), out_std)
                    elif name.endswith('.bias'):
                        value = np.zeros(tuple(param.shape))
                    elif 'norm' in name:
                        value = np.ones(tuple(param.shape))
                    else:
                        value = self._truncated_normal(tuple(param.shape), std)
                    module_name, param_name = name.rsplit('.', 1)
                    block.get_submodule(module_name).__setattr__(param_name, Parameter(value))
        self.ln_f.weight = Parameter(np.ones(tuple(self.ln_f.weight.shape)))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def sample_iterations(self, rng: Optional[_host_np.random.Generator] = None) -> int:
        """Sample r from the log-normal Poisson distribution.

        tau ~ N(log(mean_iterations) - sigma^2 / 2, sigma), sigma = 1/2
        r ~ Poisson(exp(tau)) + 1
        """
        rng = rng if rng is not None else _host_np.random.default_rng()
        sigma = 0.5
        tau = rng.normal(math.log(self.mean_iterations) - sigma ** 2 / 2, sigma)
        return int(rng.poisson(math.exp(tau))) + 1

    def _initial_state(self, shape: Tuple[int, ...]) -> NDArray:
        # sigma_s^2 = 2/5, truncated at 3 sigma.
        std = math.sqrt(2 / 5)
        return self._truncated_normal(shape, std)

    def _core_step(self, state: NDArray, e: NDArray, start_pos: int) -> NDArray:
        x = self.adapter(np.concatenate([state, e], axis=-1))
        for block in self.core:
            x = block(x, start_pos=start_pos)
        return x

    def _snapshot_caches(self, roots):
        """References to cached activations of every module under roots.

        Caches are replaced (not mutated) by the next forward, so
        keeping references is enough to restore them later.
        """
        snapshot = []

        def visit(module):
            for name, value in vars(module).items():
                if name == '_modules' or isinstance(value, Parameter):
                    continue
                if hasattr(value, 'shape') or isinstance(value, (int, float)):
                    snapshot.append((module, name, value))
            for child in module._modules.values():
                visit(child)

        for root in roots:
            visit(root)
        return snapshot

    @staticmethod
    def _restore_caches(snapshot):
        for module, name, value in snapshot:
            object.__setattr__(module, name, value)

    def forward(self,
                tokens: NDArray,
                num_iterations: Optional[int] = None,
                initial_state: Optional[NDArray] = None,
                start_pos: int = 0,
                rng: Optional[_host_np.random.Generator] = None
        ) -> NDArray:
        # tokens: (bsz, seq) of token ids. Returns logits (bsz, seq, vocab).
        if num_iterations is None:
            if self.training:
                num_iterations = self.sample_iterations(rng)
            else:
                num_iterations = self.mean_iterations
        if num_iterations < 1:
            raise ValueError('num_iterations must be at least 1')
        self._num_iterations = num_iterations
        self._start_pos = start_pos

        e = self.token_embedding(tokens) * self.embedding_scale
        for block in self.prelude:
            e = block(e, start_pos=start_pos)
        self._e = e

        if initial_state is not None:
            state = initial_state
        else:
            state = self._initial_state(tuple(e.shape))

        # Keep only the states the truncated backward needs: the input
        # of each of the last backprop_iterations steps, plus s_r.
        keep = min(num_iterations, self.backprop_iterations) + 1
        states = [state]
        snapshots = []
        for _ in range(num_iterations):
            state = self._core_step(state, e, start_pos)
            states.append(state)
            snapshots.append(
                self._snapshot_caches([self.adapter, *self.core]))
            if len(states) > keep:
                states.pop(0)
                snapshots.pop(0)
        self._states = states
        self._core_snapshots = snapshots

        x = self.ln_f(state)
        self._ln_f_snapshot = self._snapshot_caches([self.ln_f])
        for block in self.coda:
            x = block(x, start_pos=start_pos)
        self._final_hidden = self.ln_f(x)
        return self._final_hidden @ self.token_embedding.weight.swapaxes(-1, -2)

    # ------------------------------------------------------------------
    # Backward (recompute + truncated backpropagation)
    # ------------------------------------------------------------------

    def backward(self, dz: NDArray) -> Tuple[Dict[str, NDArray], Dict[str, NDArray]]:
        """Gradients w.r.t. all parameters, given d loss / d logits."""
        dw: Dict[str, NDArray] = {}
        db: Dict[str, NDArray] = {}

        # Tied head: logits = final_hidden @ E^T.
        weight = self.token_embedding.weight
        d_final = dz @ weight
        d_embedding_head = (
            dz.reshape(-1, self.vocab_size).swapaxes(-1, -2)
            @ self._final_hidden.reshape(-1, self.embed_dim)
        )

        # ln_f, second use (before the head). Its cache still holds the
        # coda output from forward.
        d_x, ln_f_dw, _ = self.ln_f.backward(d_final)
        _add_grads(dw, 'ln_f', {'weight': ln_f_dw})

        for i in reversed(range(self.coda_layers)):
            d_x, block_dw, block_db = self.coda[i].backward(d_x)
            _add_grads(dw, f'coda.{i}', block_dw)
            _add_grads(db, f'coda.{i}', block_db)

        # ln_f, first use (rescaling s_r). Restore its forward cache
        # from the snapshot taken before the coda overwrote it.
        self._restore_caches(self._ln_f_snapshot)
        d_state, ln_f_dw, _ = self.ln_f.backward(d_x)
        _add_grads(dw, 'ln_f', {'weight': ln_f_dw})

        # Core iterations, last backprop_iterations only. Each step's
        # caches are restored from the snapshot taken in forward, so
        # no recomputation is needed.
        d_e = np.zeros(tuple(self._e.shape))
        for snapshot in reversed(self._core_snapshots):
            self._restore_caches(snapshot)
            for i in reversed(range(self.core_layers)):
                d_state, block_dw, block_db = self.core[i].backward(d_state)
                _add_grads(dw, f'core.{i}', block_dw)
                _add_grads(db, f'core.{i}', block_db)
            d_concat, adapter_dw, _ = self.adapter.backward(d_state)
            _add_grads(dw, 'adapter', {'weight': adapter_dw})
            d_state = d_concat[..., :self.embed_dim]
            d_e = d_e + d_concat[..., self.embed_dim:]
        # If truncated, d_state now points into the detached state and
        # is discarded; d_e only collected the last iterations' injections.

        for i in reversed(range(self.prelude_layers)):
            d_e, block_dw, block_db = self.prelude[i].backward(d_e)
            _add_grads(dw, f'prelude.{i}', block_dw)
            _add_grads(db, f'prelude.{i}', block_db)

        _, d_embedding_input = self.token_embedding.backward(d_e * self.embedding_scale)
        _add_grads(dw, 'token_embedding',
                   {'weight': d_embedding_input + d_embedding_head})

        return dw, db

    @staticmethod
    def _recompute(fn) -> None:
        """Re-run a forward fragment during backward to restore caches.

        Raises the forward depth so nested calls are not recorded as a
        new computational graph or treated as a module boundary.
        """
        Module._forward_depth += 2
        try:
            fn()
        finally:
            Module._forward_depth -= 2

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def generate(self,
                 tokens: NDArray,
                 max_new_tokens: int,
                 num_iterations: Optional[int] = None,
                 rng: Optional[_host_np.random.Generator] = None
        ) -> NDArray:
        """Greedy generation by full recompute (no KV cache yet).

        The initial state is sampled once for the full generated length
        and sliced per step, so earlier positions keep the same s_0 as
        the sequence grows instead of being resampled every token.
        Pass a seeded ``rng`` for reproducible generation.
        """
        was_training = self.training
        self.eval()
        try:
            tokens = _host_np.array(tokens)
            full_length = tokens.shape[1] + max_new_tokens
            if rng is not None:
                std = math.sqrt(2 / 5)
                initial_state = np.asarray(_host_np.clip(
                    rng.normal(0.0, std,
                               size=(tokens.shape[0], full_length,
                                     self.embed_dim)),
                    -3 * std, 3 * std).astype(_host_np.float32))
            else:
                initial_state = self._initial_state(
                    (tokens.shape[0], full_length, self.embed_dim))
            for _ in range(max_new_tokens):
                logits = self(
                    tokens, num_iterations=num_iterations,
                    initial_state=initial_state[:, :tokens.shape[1]])
                next_token = _host_np.argmax(
                    _host_np.asarray(logits)[:, -1, :], axis=-1, keepdims=True)
                tokens = _host_np.concatenate([tokens, next_token], axis=1)
            return tokens
        finally:
            if was_training:
                self.train()

    def extra_repr(self) -> str:
        return ('vocab_size={}, embed_dim={}, num_heads={}, '
                'shape=({}, {}, {}), mean_iterations={}, '
                'backprop_iterations={}').format(
                    self.vocab_size, self.embed_dim, self.num_heads,
                    self.prelude_layers, self.core_layers, self.coda_layers,
                    self.mean_iterations, self.backprop_iterations)


# ---------------------------------------------------------------------------
# Recurloop: cross-token feedback on the shared looped backbone
# ---------------------------------------------------------------------------

NUM_STREAMS = 2


def passes_for_step(step: int) -> int:
    """Periodic multi-pass schedule: K=3 every eighth step, else K=2.

    ``step`` is zero-based, so steps 7, 15, 23, ... run three passes.
    """
    if step < 0:
        raise ValueError('step must be non-negative')
    return 3 if (step + 1) % 8 == 0 else 2


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _softplus(x):
    # Numerically stable softplus for both backends.
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


class StreamMixer(Module):
    """Dynamic Hyper-Connections mixing for two residual streams.

    Given streams ``H`` of shape ``(..., 2, D)`` the mixer computes
    input-dependent coefficients

        c = alpha * tanh(Phi RMSNorm(flatten(H))) + base

    split into ``pre`` (2,), ``post`` (2,) and ``res`` (2, 2). A
    sublayer reads ``u = sum_i pre_i H_i`` and its output ``y`` is
    written back as ``H'_i = sum_j res_ij H_j + post_i y``.

    The static ``base`` starts at the identity residual connection:
    ``pre = [0.5, 0.5]``, ``post = [1, 1]``, ``res = I``.
    """

    def __init__(self, embed_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.eps = eps
        coeff_dim = NUM_STREAMS + NUM_STREAMS + NUM_STREAMS * NUM_STREAMS
        self.phi = Linear(NUM_STREAMS * embed_dim, coeff_dim, bias=True)
        self.alpha = Parameter(np.full((coeff_dim,), 0.1))
        base = _host_np.zeros(coeff_dim, dtype=_host_np.float32)
        base[0:2] = 0.5          # pre: average the streams
        base[2:4] = 1.0          # post: write to both streams
        base[4] = 1.0            # res[0, 0]
        base[7] = 1.0            # res[1, 1]
        self.base = Parameter(base)
        # Forward caches.
        self._h = None
        self._normed = None
        self._inv_rms = None
        self._tanh_z = None
        self._pre = None
        self._post = None
        self._res = None
        self._dcoeff = None

    def _coefficients(self, h):
        # h: (..., 2, D) -> pre (..., 2), post (..., 2), res (..., 2, 2)
        flat = h.reshape(h.shape[:-2] + (NUM_STREAMS * self.embed_dim,))
        inv_rms = 1 / np.sqrt(np.mean(flat ** 2, axis=-1, keepdims=True) + self.eps)
        normed = flat * inv_rms
        z = self.phi(normed)
        tanh_z = np.tanh(z)
        coeff = self.alpha * tanh_z + self.base
        self._h = h
        self._normed = normed
        self._inv_rms = inv_rms
        self._tanh_z = tanh_z
        self._pre = coeff[..., 0:2]
        self._post = coeff[..., 2:4]
        self._res = coeff[..., 4:8].reshape(coeff.shape[:-1] + (2, 2))
        return self._pre, self._post, self._res

    def forward_pre(self, h):
        """Collapse streams to the sublayer input ``u``."""
        pre, _, _ = self._coefficients(h)
        return np.sum(pre[..., :, None] * h, axis=-2)

    def forward_post(self, h, y):
        """Write sublayer output ``y`` back into the streams."""
        # Coefficients were computed by forward_pre on the same h.
        mixed = np.matmul(self._res, h)
        return mixed + self._post[..., :, None] * y[..., None, :]

    def forward(self, h, y=None):
        # Module.__call__ entry point; the block uses pre/post directly.
        u = self.forward_pre(h)
        if y is None:
            return u
        return self.forward_post(h, y)

    def backward_post(self, d_out):
        """Gradient w.r.t. sublayer output; caches coefficient grads."""
        # d_out: (..., 2, D). Returns dy: (..., D).
        dy = np.sum(self._post[..., :, None] * d_out, axis=-2)
        # Coefficient gradients accumulated here and in backward_pre.
        dpost = np.sum(d_out * self._y[..., None, :], axis=-1)
        dres = np.matmul(d_out, self._h.swapaxes(-1, -2))
        self._dcoeff = np.concatenate(
            [np.zeros(tuple(self._pre.shape)), dpost,
             dres.reshape(dres.shape[:-2] + (4,))], axis=-1)
        self._d_out = d_out
        return dy

    def backward_pre(self, du):
        """Gradient w.r.t. streams, given d loss / d sublayer input."""
        dpre = np.sum(du[..., None, :] * self._h, axis=-1)
        # Add the pre part to the coefficient gradient from backward_post.
        zeros = np.zeros(tuple(self._dcoeff.shape))
        # Build a one-hot style addition without in-place indexing:
        # dcoeff[..., 0:2] += dpre via a padded concatenation.
        pad = np.zeros(tuple(dpre.shape[:-1]) + (6,))
        self._dcoeff = self._dcoeff + np.concatenate([dpre, pad], axis=-1)
        del zeros
        dcoeff = self._dcoeff

        # c = alpha * tanh(z) + base, z = phi(normed)
        dalpha = np.sum(dcoeff * self._tanh_z,
                        axis=tuple(range(dcoeff.ndim - 1)))
        dbase = np.sum(dcoeff, axis=tuple(range(dcoeff.ndim - 1)))
        dz = self.alpha * (1 - self._tanh_z ** 2) * dcoeff
        dnormed, phi_dw, phi_db = self.phi.backward(dz)
        # RMSNorm without affine weight.
        dn = dnormed
        dflat = self._inv_rms * (
            dn - self._normed * np.mean(dn * self._normed, axis=-1, keepdims=True))
        dh = dflat.reshape(tuple(self._h.shape))
        # Direct paths: u = sum_i pre_i H_i and H' = res H + post y.
        dh = dh + self._pre[..., :, None] * du[..., None, :]
        dh = dh + np.matmul(self._res.swapaxes(-1, -2), self._d_out)
        dw = {'phi.weight': phi_dw, 'alpha': dalpha, 'base': dbase}
        db = {'phi.bias': phi_db}
        return dh, dw, db

    def extra_repr(self) -> str:
        return 'embed_dim={}, streams={}'.format(self.embed_dim, NUM_STREAMS)


class FeedbackGate(Module):
    """Gated RMS-rescaled cross-token feedback.

        g_t = sigmoid(G RMSNorm(e_t))
        a_t = s(e_t) RMSNorm((U h_{t-1}) * g_t)

    ``s(e_t)`` is the RMS of ``e_t`` treated as a constant (detached),
    so the feedback vector has the same RMS scale as the embedding.
    ``prev_h`` must already be shifted right by one position and
    zeroed at sequence/document boundaries; ``mask`` (..., 1) can
    additionally zero the feedback at document starts.
    """

    def __init__(self, embed_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.eps = eps
        self.gate_norm = RMSNorm(embed_dim, eps=eps)
        self.gate_proj = Linear(embed_dim, embed_dim, bias=False)
        self.feedback_proj = Linear(embed_dim, embed_dim, bias=False)
        self.feedback_norm = RMSNorm(embed_dim, eps=eps)
        self._e = None
        self._prev_h = None
        self._gate = None
        self._projected = None
        self._scale = None
        self._mask = None

    def forward(self, e, prev_h, mask=None):
        # e, prev_h: (bsz, seq, D); mask: (bsz, seq, 1) or None.
        self._e = e
        self._prev_h = prev_h
        self._mask = mask
        gate = _sigmoid(self.gate_proj(self.gate_norm(e)))
        self._gate = gate
        projected = self.feedback_proj(prev_h)
        self._projected = projected
        # Detached RMS scale of the current embedding.
        scale = np.sqrt(np.mean(e ** 2, axis=-1, keepdims=True) + self.eps)
        self._scale = scale
        a = scale * self.feedback_norm(projected * gate)
        if mask is not None:
            a = a * mask
        return a

    def backward(self, da):
        """Returns (de, dprev_h, dw, db); de excludes the stream path."""
        dw, db = {}, {}
        if self._mask is not None:
            da = da * self._mask
        d_normed = da * self._scale
        d_gated, norm_dw, _ = self.feedback_norm.backward(d_normed)
        dw['feedback_norm.weight'] = norm_dw
        d_projected = d_gated * self._gate
        d_gate = d_gated * self._projected
        dprev_h, proj_dw, _ = self.feedback_proj.backward(d_projected)
        dw['feedback_proj.weight'] = proj_dw
        d_gate_pre = d_gate * self._gate * (1 - self._gate)
        d_gate_normed, gate_dw, _ = self.gate_proj.backward(d_gate_pre)
        dw['gate_proj.weight'] = gate_dw
        de, gate_norm_dw, _ = self.gate_norm.backward(d_gate_normed)
        dw['gate_norm.weight'] = gate_norm_dw
        return de, dprev_h, dw, db

    def extra_repr(self) -> str:
        return 'embed_dim={}'.format(self.embed_dim)


class RecurBlock(Module):
    """Sandwich block over two streams with Dynamic HC mixing.

    Each sublayer (attention, then MLP) reads a Dynamic-HC mixture of
    the streams and writes back through the same mixer; a sandwich
    RMSNorm renormalizes each stream after every sublayer, keeping
    the recurrent state scale bounded across depth iterations.
    """

    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 hidden_dim: Optional[int] = None,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 exclusive: bool = True
        ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.norm1 = RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(
            embed_dim, num_heads, max_seq_len=max_seq_len,
            rope_base=rope_base, exclusive=exclusive)
        self.norm2 = RMSNorm(embed_dim)
        self.norm3 = RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, hidden_dim=hidden_dim)
        self.norm4 = RMSNorm(embed_dim)
        self.mixer_attn = StreamMixer(embed_dim)
        self.mixer_mlp = StreamMixer(embed_dim)

    def forward(self, h, start_pos: int = 0):
        # h: (bsz, seq, 2, D)
        u = self.mixer_attn.forward_pre(h)
        y = self.attn(self.norm1(u), start_pos=start_pos)
        self.mixer_attn._y = y
        h = self.norm2(self.mixer_attn.forward_post(h, y))
        u = self.mixer_mlp.forward_pre(h)
        y = self.mlp(self.norm3(u))
        self.mixer_mlp._y = y
        h = self.norm4(self.mixer_mlp.forward_post(h, y))
        return h

    def backward(self, dh):
        dw, db = {}, {}
        # MLP sublayer, reversed.
        d_mixed, norm4_dw, _ = self.norm4.backward(dh)
        dw['norm4.weight'] = norm4_dw
        dy = self.mixer_mlp.backward_post(d_mixed)
        d_normed, mlp_dw, _ = self.mlp.backward(dy)
        _add_grads(dw, 'mlp', mlp_dw)
        du, norm3_dw, _ = self.norm3.backward(d_normed)
        dw['norm3.weight'] = norm3_dw
        dh, mixer_dw, mixer_db = self.mixer_mlp.backward_pre(du)
        _add_grads(dw, 'mixer_mlp', mixer_dw)
        _add_grads(db, 'mixer_mlp', mixer_db)
        # Attention sublayer, reversed.
        d_mixed, norm2_dw, _ = self.norm2.backward(dh)
        dw['norm2.weight'] = norm2_dw
        dy = self.mixer_attn.backward_post(d_mixed)
        d_normed, attn_dw, attn_db = self.attn.backward(dy)
        _add_grads(dw, 'attn', attn_dw)
        _add_grads(db, 'attn', attn_db)
        du, norm1_dw, _ = self.norm1.backward(d_normed)
        dw['norm1.weight'] = norm1_dw
        dh, mixer_dw, mixer_db = self.mixer_attn.backward_pre(du)
        _add_grads(dw, 'mixer_attn', mixer_dw)
        _add_grads(db, 'mixer_attn', mixer_db)
        return dh, dw, db

    def extra_repr(self) -> str:
        return 'embed_dim={}, num_heads={}'.format(self.embed_dim, self.num_heads)


def _snapshot_caches(roots):
    """References to cached activations of every module under roots."""
    snapshot = []

    def visit(module):
        for name, value in vars(module).items():
            if name == '_modules' or isinstance(value, Parameter):
                continue
            if hasattr(value, 'shape') or isinstance(value, (int, float)):
                snapshot.append((module, name, value))
        for child in module._modules.values():
            visit(child)

    for root in roots:
        visit(root)
    return snapshot


def _restore_caches(snapshot):
    for module, name, value in snapshot:
        object.__setattr__(module, name, value)


class Recurloop(Module):
    """Recurloop language model (Feng et al., 2026) with XSA.

    Defaults are the ~0.1B configuration chosen for Kaggle training:
    embed_dim 1024, heads 16, hidden 2816, shape (2, 2, 2), core
    iterations T=4, feedback strength 0.3. The exact parameter count
    is reported by :meth:`num_parameters`.

    Forward runs ``num_passes`` passes over the sequence. Pass 1 has
    zero feedback; pass k > 1 feeds the shifted final hidden states
    of pass k - 1 back into the input streams. The returned logits
    are from the last pass; training losses apply from pass 2 onward
    (see ``torch_impl``), and :meth:`backward` accepts either one
    gradient array (last pass) or a list with one entry per pass
    (``None`` for pass 1).

    Generation is full-recompute: each new token reruns all passes
    over the whole prefix, so the cross-token state is always the
    exact training-time quantity. There is no KV cache; per-pass
    caches would be needed for incremental decoding.
    """

    def __init__(self,
                 vocab_size: int = 16384,
                 embed_dim: int = 1024,
                 num_heads: int = 16,
                 prelude_layers: int = 2,
                 core_layers: int = 2,
                 coda_layers: int = 2,
                 hidden_dim: Optional[int] = 2816,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 core_iterations: int = 4,
                 backprop_iterations: int = 4,
                 feedback_strength: float = 0.3,
                 exclusive: bool = True
        ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.prelude_layers = prelude_layers
        self.core_layers = core_layers
        self.coda_layers = coda_layers
        self.hidden_dim = hidden_dim
        self.core_iterations = core_iterations
        self.backprop_iterations = backprop_iterations
        self.feedback_strength = feedback_strength
        self.exclusive = exclusive
        self.embedding_scale = math.sqrt(embed_dim)

        def make_recur_blocks(count):
            return ModuleList([
                RecurBlock(embed_dim, num_heads, hidden_dim=hidden_dim,
                           max_seq_len=max_seq_len, rope_base=rope_base,
                           exclusive=exclusive)
                for _ in range(count)
            ])

        self.token_embedding = Embedding(vocab_size, embed_dim)
        self.feedback = FeedbackGate(embed_dim)
        self.prelude = make_recur_blocks(prelude_layers)
        self.core = make_recur_blocks(core_layers)
        self.injection = Linear(embed_dim, embed_dim, bias=False)
        # Parcae channel-wise decay per stream: D = exp(-softplus(raw)).
        # raw = -2.2 gives softplus ~= 0.105 and D ~= 0.90 at init.
        self.decay_raw = Parameter(
            np.full((NUM_STREAMS, embed_dim), -2.2))
        self.readout_mix = Parameter(np.zeros((NUM_STREAMS,)))
        self.coda = ModuleList([
            SandwichBlock(embed_dim, num_heads, hidden_dim=hidden_dim,
                          max_seq_len=max_seq_len, rope_base=rope_base,
                          exclusive=exclusive)
            for _ in range(coda_layers)
        ])
        self.ln_f = RMSNorm(embed_dim)

        self._reset_parameters()
        self._passes: List[dict] = []
        self._num_passes = 0

    # ------------------------------------------------------------------
    # Configuration / parameter count
    # ------------------------------------------------------------------

    def config_dict(self) -> dict:
        return {
            'vocab_size': self.vocab_size,
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'prelude_layers': self.prelude_layers,
            'core_layers': self.core_layers,
            'coda_layers': self.coda_layers,
            'hidden_dim': self.hidden_dim,
            'core_iterations': self.core_iterations,
            'backprop_iterations': self.backprop_iterations,
            'feedback_strength': self.feedback_strength,
            'exclusive': self.exclusive,
        }

    def num_parameters(self) -> int:
        return int(sum(int(_host_np.prod(param.shape))
                       for param in self.parameters()))

    # ------------------------------------------------------------------
    # Initialization (Takase-style, as in Huginn)
    # ------------------------------------------------------------------

    def _truncated_normal(self, shape, std):
        values = np.random.normal(0.0, std, size=shape)
        return np.clip(values, -3 * std, 3 * std)

    def _reset_parameters(self) -> None:
        h = self.embed_dim
        effective_depth = (
            self.prelude_layers
            + self.core_iterations * self.core_layers
            + self.coda_layers
        )
        std = math.sqrt(2 / (5 * h))
        out_std = std / math.sqrt(2 * effective_depth)

        def reset_block(block):
            for name, param in list(block.named_parameters()):
                if name.endswith('out_proj.weight') or name.endswith('down_proj.weight'):
                    value = self._truncated_normal(tuple(param.shape), out_std)
                elif name.endswith('.bias') and 'mixer' not in name:
                    value = np.zeros(tuple(param.shape))
                elif 'norm' in name:
                    value = np.ones(tuple(param.shape))
                elif 'mixer' in name:
                    # Keep the Dynamic HC identity start: small phi,
                    # alpha/base untouched.
                    if name.endswith('phi.weight'):
                        value = self._truncated_normal(tuple(param.shape), 0.01)
                    elif name.endswith('phi.bias'):
                        value = np.zeros(tuple(param.shape))
                    else:
                        continue
                else:
                    value = self._truncated_normal(tuple(param.shape), std)
                module_name, param_name = name.rsplit('.', 1)
                block.get_submodule(module_name).__setattr__(
                    param_name, Parameter(value))

        self.token_embedding.weight = Parameter(
            self._truncated_normal(tuple(self.token_embedding.weight.shape), std))
        for name, param in list(self.feedback.named_parameters()):
            if 'norm' in name:
                value = np.ones(tuple(param.shape))
            else:
                value = self._truncated_normal(tuple(param.shape), std)
            module_name, param_name = name.rsplit('.', 1)
            self.feedback.get_submodule(module_name).__setattr__(
                param_name, Parameter(value))
        self.injection.weight = Parameter(
            self._truncated_normal(tuple(self.injection.weight.shape), std))
        for blocks in (self.prelude, self.core, self.coda):
            for block in blocks:
                reset_block(block)
        self.ln_f.weight = Parameter(np.ones(tuple(self.ln_f.weight.shape)))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _decay(self):
        return np.exp(-_softplus(self.decay_raw))

    def _readout_weights(self):
        shifted = self.readout_mix - np.max(self.readout_mix)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def _run_pass(self, tokens, prev_h, feedback_mask, start_pos):
        """One pass; returns (logits, final_hidden, cache dict)."""
        cache = {}
        e = self.token_embedding(tokens) * self.embedding_scale
        cache['embedding_snapshot'] = _snapshot_caches([self.token_embedding])
        cache['e'] = e
        if prev_h is None:
            prev_h = np.zeros(tuple(e.shape))
        # Shift right by one position; position 0 gets zero feedback.
        shifted = np.concatenate(
            [np.zeros(tuple(e.shape[:1]) + (1, self.embed_dim)),
             prev_h[:, :-1]], axis=1)
        a = self.feedback(e, shifted, mask=feedback_mask)
        cache['feedback_snapshot'] = _snapshot_caches([self.feedback])
        streams = np.stack([e, e + self.feedback_strength * a], axis=2)
        cache['streams_in'] = streams

        x = streams
        cache['prelude_snapshots'] = []
        for block in self.prelude:
            x = block(x, start_pos=start_pos)
            cache['prelude_snapshots'].append(_snapshot_caches([block]))
        cache['x'] = x

        # Core loop: H <- Core(D * H + J(X)), starting from H = X.
        decay = self._decay()
        cache['decay'] = decay
        injected = self.injection(x)
        cache['injection_snapshot'] = _snapshot_caches([self.injection])
        cache['injected'] = injected
        h = x
        cache['core_inputs'] = []
        cache['core_snapshots'] = []
        for _ in range(self.core_iterations):
            cache['core_inputs'].append(h)
            h = decay * h + injected
            snapshots = []
            for block in self.core:
                h = block(h, start_pos=start_pos)
                snapshots.append(_snapshot_caches([block]))
            cache['core_snapshots'].append(snapshots)
        cache['h_core'] = h

        weights = self._readout_weights()
        cache['readout_weights'] = weights
        combined = np.sum(weights[None, None, :, None] * h, axis=2)
        cache['combined'] = combined
        y = self.ln_f(combined)
        cache['ln_f_first_snapshot'] = _snapshot_caches([self.ln_f])
        cache['coda_snapshots'] = []
        for block in self.coda:
            y = block(y, start_pos=start_pos)
            cache['coda_snapshots'].append(_snapshot_caches([block]))
        final_hidden = self.ln_f(y)
        cache['ln_f_second_snapshot'] = _snapshot_caches([self.ln_f])
        cache['final_hidden'] = final_hidden
        logits = final_hidden @ self.token_embedding.weight.swapaxes(-1, -2)
        return logits, final_hidden, cache

    def forward(self,
                tokens,
                num_passes: int = 2,
                feedback_mask=None,
                start_pos: int = 0,
                return_all_passes: bool = False):
        """Logits from the last pass (or a list with return_all_passes).

        ``feedback_mask`` has shape (bsz, seq, 1) with 0 at document
        starts; position 0 always has zero feedback.
        """
        if num_passes < 1:
            raise ValueError('num_passes must be at least 1')
        self._num_passes = num_passes
        self._passes = []
        prev_h = None
        all_logits = []
        logits = None
        for _ in range(num_passes):
            logits, prev_h, cache = self._run_pass(
                tokens, prev_h, feedback_mask, start_pos)
            self._passes.append(cache)
            all_logits.append(logits)
        if return_all_passes:
            return all_logits
        return logits

    # ------------------------------------------------------------------
    # Backward
    # ------------------------------------------------------------------

    def backward(self, dz):
        """Parameter gradients given d loss / d logits.

        ``dz`` is either one array for the last pass or a sequence
        with one entry per pass (``None`` skips that pass's loss,
        which is how pass 1 is treated in training).
        """
        if isinstance(dz, (list, tuple)):
            dz_list = list(dz)
            if len(dz_list) != self._num_passes:
                raise ValueError('dz list must have one entry per pass')
        else:
            dz_list = [None] * (self._num_passes - 1) + [dz]

        dw: Dict[str, NDArray] = {}
        db: Dict[str, NDArray] = {}
        # Gradient flowing into this pass's final hidden from the
        # feedback path of the next pass.
        d_final_feedback = None

        for pass_index in reversed(range(self._num_passes)):
            cache = self._passes[pass_index]
            dz_pass = dz_list[pass_index]
            d_final = np.zeros(tuple(cache['final_hidden'].shape))
            if dz_pass is not None:
                d_final = d_final + dz_pass @ self.token_embedding.weight
                d_head = (
                    dz_pass.reshape(-1, self.vocab_size).swapaxes(-1, -2)
                    @ cache['final_hidden'].reshape(-1, self.embed_dim))
                _add_grads(dw, 'token_embedding', {'weight': d_head})
            if d_final_feedback is not None:
                d_final = d_final + d_final_feedback

            _restore_caches(cache['ln_f_second_snapshot'])
            d_y, ln_f_dw, _ = self.ln_f.backward(d_final)
            _add_grads(dw, 'ln_f', {'weight': ln_f_dw})
            for i in reversed(range(self.coda_layers)):
                _restore_caches(cache['coda_snapshots'][i])
                d_y, block_dw, block_db = self.coda[i].backward(d_y)
                _add_grads(dw, f'coda.{i}', block_dw)
                _add_grads(db, f'coda.{i}', block_db)
            _restore_caches(cache['ln_f_first_snapshot'])
            d_combined, ln_f_dw, _ = self.ln_f.backward(d_y)
            _add_grads(dw, 'ln_f', {'weight': ln_f_dw})

            # Readout mixing: combined = sum_i w_i H_i, w = softmax(mix).
            weights = cache['readout_weights']
            h_core = cache['h_core']
            d_h = weights[None, None, :, None] * d_combined[:, :, None, :]
            d_weights = np.sum(
                d_combined[:, :, None, :] * h_core, axis=(0, 1, 3))
            d_readout_mix = weights * (d_weights - np.sum(weights * d_weights))
            _add_grads(dw, '', {'readout_mix': d_readout_mix})

            # Core iterations, truncated to the last backprop_iterations.
            decay = cache['decay']
            d_injected = np.zeros(tuple(cache['injected'].shape))
            d_decay = np.zeros(tuple(decay.shape))
            first_kept = max(0, self.core_iterations - self.backprop_iterations)
            for iteration in reversed(range(first_kept, self.core_iterations)):
                for i in reversed(range(self.core_layers)):
                    _restore_caches(cache['core_snapshots'][iteration][i])
                    d_h, block_dw, block_db = self.core[i].backward(d_h)
                    _add_grads(dw, f'core.{i}', block_dw)
                    _add_grads(db, f'core.{i}', block_db)
                # h_in = decay * H_prev + injected
                h_prev = cache['core_inputs'][iteration]
                d_decay = d_decay + np.sum(
                    d_h * h_prev, axis=tuple(range(d_h.ndim - 2)))
                d_injected = d_injected + d_h
                d_h = decay * d_h
            # D = exp(-softplus(raw)); dD/draw = -D * sigmoid(raw).
            d_decay_raw = -decay * _sigmoid(self.decay_raw) * d_decay
            _add_grads(dw, '', {'decay_raw': d_decay_raw})

            _restore_caches(cache['injection_snapshot'])
            d_x_injected, injection_dw, _ = self.injection.backward(d_injected)
            _add_grads(dw, 'injection', {'weight': injection_dw})
            d_x = d_x_injected
            if first_kept == 0:
                # H started at X, so the boundary gradient reaches X.
                d_x = d_x + d_h

            for i in reversed(range(self.prelude_layers)):
                _restore_caches(cache['prelude_snapshots'][i])
                d_x, block_dw, block_db = self.prelude[i].backward(d_x)
                _add_grads(dw, f'prelude.{i}', block_dw)
                _add_grads(db, f'prelude.{i}', block_db)

            # Streams: [e, e + alpha a].
            d_e = d_x[:, :, 0] + d_x[:, :, 1]
            d_a = self.feedback_strength * d_x[:, :, 1]
            _restore_caches(cache['feedback_snapshot'])
            d_e_gate, d_shifted, feedback_dw, feedback_db = \
                self.feedback.backward(d_a)
            _add_grads(dw, 'feedback', feedback_dw)
            _add_grads(db, 'feedback', feedback_db)
            d_e = d_e + d_e_gate

            _restore_caches(cache['embedding_snapshot'])
            _, d_embedding = self.token_embedding.backward(
                d_e * self.embedding_scale)
            _add_grads(dw, 'token_embedding', {'weight': d_embedding})

            # Unshift: position t of prev_h fed position t + 1.
            if pass_index > 0:
                d_final_feedback = np.concatenate(
                    [d_shifted[:, 1:],
                     np.zeros(tuple(d_shifted.shape[:1]) + (1, self.embed_dim))],
                    axis=1)
            else:
                d_final_feedback = None

        return dw, db

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def generate(self,
                 tokens,
                 max_new_tokens: int,
                 num_passes: int = 2,
                 temperature: float = 0.0,
                 top_p: float = 1.0,
                 eos_token_id: Optional[int] = None,
                 rng: Optional[_host_np.random.Generator] = None):
        """Generate by full recompute over the growing prefix.

        Every step reruns all passes, so position t always receives
        feedback from the exact final hidden state of position t - 1
        in the previous pass. ``temperature=0`` is greedy decoding.
        """
        was_training = self.training
        self.eval()
        try:
            tokens = _host_np.array(tokens, dtype=_host_np.int64)
            if tokens.ndim == 1:
                tokens = tokens[None, :]
            rng = rng if rng is not None else _host_np.random.default_rng()
            for _ in range(max_new_tokens):
                logits = _host_np.asarray(
                    self(tokens, num_passes=num_passes))[:, -1, :]
                if temperature <= 0:
                    next_token = _host_np.argmax(logits, axis=-1, keepdims=True)
                else:
                    probs = _host_np.exp(
                        (logits - logits.max(axis=-1, keepdims=True))
                        / temperature)
                    probs = probs / probs.sum(axis=-1, keepdims=True)
                    if top_p < 1.0:
                        order = _host_np.argsort(-probs, axis=-1)
                        sorted_probs = _host_np.take_along_axis(probs, order, axis=-1)
                        cumulative = _host_np.cumsum(sorted_probs, axis=-1)
                        keep = cumulative - sorted_probs < top_p
                        sorted_probs = sorted_probs * keep
                        sorted_probs = sorted_probs / sorted_probs.sum(
                            axis=-1, keepdims=True)
                        probs = _host_np.zeros_like(probs)
                        _host_np.put_along_axis(probs, order, sorted_probs, axis=-1)
                    next_token = _host_np.array([
                        [rng.choice(len(row), p=row)] for row in probs])
                tokens = _host_np.concatenate([tokens, next_token], axis=1)
                if eos_token_id is not None and tokens.shape[0] == 1 \
                        and int(next_token[0, 0]) == eos_token_id:
                    break
            return tokens
        finally:
            if was_training:
                self.train()

    def extra_repr(self) -> str:
        return ('vocab_size={}, embed_dim={}, num_heads={}, '
                'shape=({}, {}, {}), core_iterations={}').format(
                    self.vocab_size, self.embed_dim, self.num_heads,
                    self.prelude_layers, self.core_layers, self.coda_layers,
                    self.core_iterations)
