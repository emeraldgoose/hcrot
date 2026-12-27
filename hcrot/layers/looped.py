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

The Recurloop structure follows the paper and the authors' released
inference code, reimplemented from the formulas (the official code
has no license and was not copied): official Dynamic HC router
parameterization, random core initial state with coupled
decay/injection, ``C`` readout through a two-stream coda, pre-norm
blocks with relu-squared MLP, interleaved RoPE and QK norm. XSA is
our addition. Remaining deviations (initialization details, RoPE
base, scale coefficients for the ~0.1B configuration) are listed in
``docs/recurloop.md``; the PyTorch mirror in ``torch_impl`` uses
exactly the same formulas.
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
from .norm import LayerNorm, RMSNorm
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
                 exclusive: bool = True,
                 qk_bias: bool = True,
                 qk_norm: bool = False,
                 rope_interleaved: bool = False
        ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError('head_dim must be even for RoPE')

        self.q_proj = Linear(embed_dim, embed_dim, bias=qk_bias)
        self.k_proj = Linear(embed_dim, embed_dim, bias=qk_bias)
        self.v_proj = Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = Linear(embed_dim, embed_dim, bias=False)
        if qk_bias:
            # Start from zero query/key biases, as in the original Huginn.
            self.q_proj.bias = Parameter(np.zeros((1, embed_dim)))
            self.k_proj.bias = Parameter(np.zeros((1, embed_dim)))

        self.exclusive = exclusive
        # Recurloop applies a weightless RMSNorm to q/k after RoPE.
        self.qk_norm = qk_norm
        self.rope = RotaryEmbedding(
            self.head_dim, max_seq_len=max_seq_len, base=rope_base,
            interleaved=rope_interleaved)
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
        if self.qk_norm:
            self._q_inv_rms = 1 / np.sqrt(
                np.mean(self.q ** 2, axis=-1, keepdims=True) + 1e-6)
            self._k_inv_rms = 1 / np.sqrt(
                np.mean(self.k ** 2, axis=-1, keepdims=True) + 1e-6)
            self.q = self.q * self._q_inv_rms
            self.k = self.k * self._k_inv_rms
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

        if self.qk_norm:
            # Weightless RMSNorm backward for q and k.
            d_q = self._q_inv_rms * (
                d_q - self.q * np.mean(d_q * self.q, axis=-1, keepdims=True))
            d_k = self._k_inv_rms * (
                d_k - self.k * np.mean(d_k * self.k, axis=-1, keepdims=True))

        # RoPE backward is the inverse rotation.
        d_q = self.rope.backward(d_q, start_pos=self._last_start_pos)
        d_k = self.rope.backward(d_k, start_pos=self._last_start_pos)

        dx_q, q_dw, q_db = self.q_proj.backward(self._merge_heads(d_q))
        dw['q_proj.weight'] = q_dw
        if q_db is not None:
            db['q_proj.bias'] = q_db
        dx_k, k_dw, k_db = self.k_proj.backward(self._merge_heads(d_k))
        dw['k_proj.weight'] = k_dw
        if k_db is not None:
            db['k_proj.bias'] = k_db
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


def _rms_norm_weightless(x, eps):
    """RMSNorm without affine weight, as in the official feedback."""
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)


class StreamMixer(Module):
    """Dynamic Hyper-Connections router for two residual streams.

    Follows the official Recurloop router parameterization. With
    streams ``H`` of shape ``(..., 2, D)`` and ``Z = LayerNorm(H)``
    applied per stream, the coefficients are

        A = static_alpha + alpha_scale * tanh(Z @ dynamic_alpha_fn)
        b = static_beta  + beta_scale  * tanh(Z @ dynamic_beta_fn)

    where ``A`` has shape ``(..., 2, 3)`` and ``b`` shape ``(..., 2)``.
    Reading computes ``Y = A^T H`` of shape ``(..., 3, D)``: ``Y_0``
    is the sublayer input and ``Y_1, Y_2`` are the residual streams.
    Writing returns ``Y_{1:} + b_i * update`` per stream.

    Initialization (the official code ships checkpoint weights only,
    so this is our choice): ``static_alpha`` starts at the identity
    residual connection with an averaged read, ``static_beta`` at
    one, the dynamic projections small and the dynamic scales at
    0.01, so training starts close to a plain residual block.
    """

    def __init__(self, embed_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.layer_norm = LayerNorm(embed_dim, eps=eps)
        static_alpha = _host_np.zeros((NUM_STREAMS, 3), dtype=_host_np.float32)
        static_alpha[:, 0] = 0.5   # read: average the streams
        static_alpha[0, 1] = 1.0   # residual stream 0
        static_alpha[1, 2] = 1.0   # residual stream 1
        self.static_alpha = Parameter(static_alpha)
        self.static_beta = Parameter(np.ones((NUM_STREAMS,)))
        self.dynamic_alpha_fn = Parameter(
            np.random.normal(0.0, 0.01, size=(embed_dim, 3)))
        self.dynamic_beta_fn = Parameter(
            np.random.normal(0.0, 0.01, size=(embed_dim,)))
        self.dynamic_alpha_scale = Parameter(np.full((1,), 0.01))
        self.dynamic_beta_scale = Parameter(np.full((1,), 0.01))
        # Forward caches.
        self._h = None
        self._z = None
        self._a = None
        self._b = None
        self._tanh_alpha = None
        self._tanh_beta = None
        self._y = None
        self._d_residual = None
        self._db = None

    def _coefficients(self, h):
        # h: (..., 2, D) -> a (..., 2, 3), b (..., 2)
        z = self.layer_norm(h)
        tanh_alpha = np.tanh(z @ self.dynamic_alpha_fn)
        tanh_beta = np.tanh(z @ self.dynamic_beta_fn)
        a = self.static_alpha + self.dynamic_alpha_scale * tanh_alpha
        b = self.static_beta + self.dynamic_beta_scale * tanh_beta
        self._h = h
        self._z = z
        self._a = a
        self._b = b
        self._tanh_alpha = tanh_alpha
        self._tanh_beta = tanh_beta
        return a, b

    def forward_pre(self, h):
        """Collapse streams to the sublayer input ``u = Y_0``."""
        a, _ = self._coefficients(h)
        y = np.matmul(a.swapaxes(-1, -2), h)  # (..., 3, D)
        self._residual = y[..., 1:, :]
        return y[..., 0, :]

    def forward_post(self, h, y):
        """Write sublayer output ``y`` back into the streams."""
        # Coefficients and residual were computed by forward_pre.
        self._y = y
        return self._residual + self._b[..., :, None] * y[..., None, :]

    def forward(self, h, y=None):
        # Module.__call__ entry point; the block uses pre/post directly.
        u = self.forward_pre(h)
        if y is None:
            return u
        return self.forward_post(h, y)

    def backward_post(self, d_out):
        """Gradient w.r.t. sublayer output; caches residual/beta grads."""
        # d_out: (..., 2, D). Returns dy: (..., D).
        dy = np.sum(self._b[..., :, None] * d_out, axis=-2)
        self._d_residual = d_out
        self._db = np.sum(d_out * self._y[..., None, :], axis=-1)
        return dy

    def backward_pre(self, du):
        """Gradient w.r.t. streams, given d loss / d sublayer input."""
        # Y = A^T H with Y_0 = u and Y_1: = residual.
        d_y = np.concatenate([du[..., None, :], self._d_residual], axis=-2)
        # dA_ij = sum_D dY_j H_i ; dH_i = sum_j A_ij dY_j.
        d_a = np.matmul(self._h, d_y.swapaxes(-1, -2))
        dh = np.matmul(self._a, d_y)
        db = self._db

        reduce_axes = tuple(range(d_a.ndim - 2))
        d_static_alpha = np.sum(d_a, axis=reduce_axes)
        d_static_beta = np.sum(db, axis=tuple(range(db.ndim - 1)))
        d_alpha_scale = np.sum(
            d_a * self._tanh_alpha, axis=tuple(range(d_a.ndim)))
        d_beta_scale = np.sum(
            db * self._tanh_beta, axis=tuple(range(db.ndim)))
        d_pre_alpha = (self.dynamic_alpha_scale
                       * (1 - self._tanh_alpha ** 2) * d_a)
        d_pre_beta = (self.dynamic_beta_scale
                      * (1 - self._tanh_beta ** 2) * db)
        z_flat = self._z.reshape(-1, self.embed_dim)
        d_dynamic_alpha_fn = (
            z_flat.swapaxes(-1, -2)
            @ d_pre_alpha.reshape(-1, 3))
        d_dynamic_beta_fn = np.sum(
            self._z * d_pre_beta[..., None],
            axis=tuple(range(self._z.ndim - 1)))
        dz = (d_pre_alpha @ self.dynamic_alpha_fn.swapaxes(-1, -2)
              + d_pre_beta[..., None] * self.dynamic_beta_fn)
        dh_ln, ln_dw, ln_db = self.layer_norm.backward(dz)
        dh = dh + dh_ln
        dw = {
            'layer_norm.weight': ln_dw,
            'static_alpha': d_static_alpha,
            'static_beta': d_static_beta,
            'dynamic_alpha_fn': d_dynamic_alpha_fn,
            'dynamic_beta_fn': d_dynamic_beta_fn,
            'dynamic_alpha_scale': np.reshape(d_alpha_scale, (1,)),
            'dynamic_beta_scale': np.reshape(d_beta_scale, (1,)),
        }
        db_dict = {'layer_norm.bias': ln_db}
        return dh, dw, db_dict

    def extra_repr(self) -> str:
        return 'embed_dim={}, streams={}'.format(self.embed_dim, NUM_STREAMS)


class FeedbackGate(Module):
    """Gated RMS-rescaled cross-token feedback (official form).

        g_t = sigmoid(G RMSNorm(e_t))
        a_t = s(e_t) RMSNorm((U h_{t-1}) * g_t)

    Both RMSNorms are weightless with eps=1e-5 and ``s(e_t)`` is the
    RMS of ``e_t`` including its gradient (not detached), matching
    the official implementation. ``prev_h`` must already be shifted
    right by one position; ``mask`` (..., 1) zeroes the feedback at
    document boundaries.
    """

    def __init__(self, embed_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.eps = eps
        self.gate_proj = Linear(embed_dim, embed_dim, bias=False)
        self.feedback_proj = Linear(embed_dim, embed_dim, bias=False)
        self._e = None
        self._gate = None
        self._projected = None
        self._normed = None
        self._scale = None
        self._mask = None

    def forward(self, e, prev_h, mask=None):
        # e, prev_h: (bsz, seq, D); mask: (bsz, seq, 1) or None.
        self._e = e
        self._mask = mask
        gate = _sigmoid(self.gate_proj(_rms_norm_weightless(e, self.eps)))
        self._gate = gate
        projected = self.feedback_proj(prev_h)
        self._projected = projected
        normed = _rms_norm_weightless(projected * gate, self.eps)
        self._normed = normed
        scale = np.sqrt(np.mean(e ** 2, axis=-1, keepdims=True) + self.eps)
        self._scale = scale
        a = scale * normed
        if mask is not None:
            a = a * mask
        return a

    def backward(self, da):
        """Returns (de, dprev_h, dw, db); de excludes the stream path."""
        dw, db = {}, {}
        if self._mask is not None:
            da = da * self._mask
        # a = s(e) * normed, s = sqrt(mean(e^2) + eps).
        d_scale = np.sum(da * self._normed, axis=-1, keepdims=True)
        de = d_scale * self._e / (self.embed_dim * self._scale)
        d_normed = da * self._scale
        gated = self._projected * self._gate
        inv_rms = 1 / np.sqrt(
            np.mean(gated ** 2, axis=-1, keepdims=True) + self.eps)
        d_gated = inv_rms * (
            d_normed
            - self._normed * np.mean(d_normed * self._normed,
                                     axis=-1, keepdims=True))
        d_projected = d_gated * self._gate
        d_gate = d_gated * self._projected
        dprev_h, proj_dw, _ = self.feedback_proj.backward(d_projected)
        dw['feedback_proj.weight'] = proj_dw
        d_gate_pre = d_gate * self._gate * (1 - self._gate)
        d_gate_normed, gate_dw, _ = self.gate_proj.backward(d_gate_pre)
        dw['gate_proj.weight'] = gate_dw
        inv_rms_e = 1 / np.sqrt(
            np.mean(self._e ** 2, axis=-1, keepdims=True) + self.eps)
        e_hat = self._e * inv_rms_e
        de = de + inv_rms_e * (
            d_gate_normed
            - e_hat * np.mean(d_gate_normed * e_hat, axis=-1, keepdims=True))
        return de, dprev_h, dw, db

    def extra_repr(self) -> str:
        return 'embed_dim={}'.format(self.embed_dim)


class Injection(Module):
    """Parcae/Mamba-style coupled decay and input injection.

        dt = softplus(dt_bias)
        x <- x * exp(-dt * exp(A_log)) + dt * (p @ B^T)

    ``x`` and ``p`` are two-stream states ``(..., 2, D)``; ``dt`` and
    ``A_log`` are per-channel ``(D,)`` shared across streams, as in
    the official adapter. ``B`` is stored in the official ``(out,
    in)`` layout. Initialization is our choice (official weights
    come from a checkpoint): ``dt`` starts at 0.1 and ``A_log`` at
    zero, so the initial decay is ``exp(-0.1) ~= 0.90``.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        # softplus^-1(0.1) = log(exp(0.1) - 1).
        self.dt_bias = Parameter(
            np.full((embed_dim,), math.log(math.exp(0.1) - 1)))
        self.A_log = Parameter(np.zeros((embed_dim,)))
        self.B = Parameter(np.random.normal(
            0.0, math.sqrt(2 / (5 * embed_dim)), size=(embed_dim, embed_dim)))
        self._x = None
        self._p = None
        self._q = None
        self._dt = None
        self._decay = None

    def forward(self, x, p):
        dt = _softplus(self.dt_bias)
        decay = np.exp(-dt * np.exp(self.A_log))
        q = p @ self.B.swapaxes(-1, -2)
        self._x = x
        self._p = p
        self._q = q
        self._dt = dt
        self._decay = decay
        return decay * x + dt * q

    def backward(self, dy):
        """Returns (dx, dp, dw, db)."""
        dt, decay = self._dt, self._decay
        exp_a = np.exp(self.A_log)
        reduce_axes = tuple(range(dy.ndim - 1))
        d_decay = np.sum(dy * self._x, axis=reduce_axes)
        d_dt = (np.sum(dy * self._q, axis=reduce_axes)
                - d_decay * decay * exp_a)
        d_a_log = -d_decay * decay * dt * exp_a
        d_dt_bias = d_dt * _sigmoid(self.dt_bias)
        d_q = dt * dy
        p_flat = self._p.reshape(-1, self.embed_dim)
        d_q_flat = d_q.reshape(-1, self.embed_dim)
        d_b = d_q_flat.swapaxes(-1, -2) @ p_flat
        dp = d_q @ self.B
        dx = decay * dy
        dw = {'dt_bias': d_dt_bias, 'A_log': d_a_log, 'B': d_b}
        return dx, dp, dw, {}

    def extra_repr(self) -> str:
        return 'embed_dim={}'.format(self.embed_dim)


class ReluSquaredMLP(Module):
    """Official Recurloop MLP: ``proj(relu(fc(x))^2 * 0.5)``, no biases."""

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.fc = Linear(embed_dim, hidden_dim, bias=False)
        self.proj = Linear(hidden_dim, embed_dim, bias=False)
        self._mid = None

    def forward(self, x):
        mid = self.fc(x)
        self._mid = mid
        return self.proj(np.maximum(mid, 0) ** 2 * 0.5)

    def backward(self, dy):
        d_hidden, proj_dw, _ = self.proj.backward(dy)
        # d/dmid [relu(mid)^2 * 0.5] = relu(mid).
        d_mid = d_hidden * np.maximum(self._mid, 0)
        dx, fc_dw, _ = self.fc.backward(d_mid)
        return dx, {'fc.weight': fc_dw, 'proj.weight': proj_dw}, {}

    def extra_repr(self) -> str:
        return 'embed_dim={}, hidden_dim={}'.format(
            self.embed_dim, self.hidden_dim)


class RecurBlock(Module):
    """Official Recurloop block: pre-norm with Dynamic HC routing.

    Each sublayer reads a router mixture of the two streams, applies
    a pre-norm attention or MLP, and writes back through the same
    router. Attention has no biases, uses interleaved RoPE and a
    weightless QK RMSNorm, plus XSA (our addition, default on).
    """

    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 hidden_dim: Optional[int] = None,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 exclusive: bool = True,
                 norm_eps: float = 1e-5
        ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if hidden_dim is None:
            hidden_dim = 4 * embed_dim
        self.norm1 = RMSNorm(embed_dim, eps=norm_eps)
        self.attn = CausalSelfAttention(
            embed_dim, num_heads, max_seq_len=max_seq_len,
            rope_base=rope_base, exclusive=exclusive,
            qk_bias=False, qk_norm=True, rope_interleaved=True)
        self.norm2 = RMSNorm(embed_dim, eps=norm_eps)
        self.mlp = ReluSquaredMLP(embed_dim, hidden_dim)
        self.mixer_attn = StreamMixer(embed_dim)
        self.mixer_mlp = StreamMixer(embed_dim)

    def forward(self, h, start_pos: int = 0):
        # h: (bsz, seq, 2, D)
        u = self.mixer_attn.forward_pre(h)
        y = self.attn(self.norm1(u), start_pos=start_pos)
        h = self.mixer_attn.forward_post(h, y)
        u = self.mixer_mlp.forward_pre(h)
        y = self.mlp(self.norm2(u))
        h = self.mixer_mlp.forward_post(h, y)
        return h

    def backward(self, dh):
        dw, db = {}, {}
        # MLP sublayer, reversed.
        dy = self.mixer_mlp.backward_post(dh)
        d_normed, mlp_dw, _ = self.mlp.backward(dy)
        _add_grads(dw, 'mlp', mlp_dw)
        du, norm2_dw, _ = self.norm2.backward(d_normed)
        dw['norm2.weight'] = norm2_dw
        dh, mixer_dw, mixer_db = self.mixer_mlp.backward_pre(du)
        _add_grads(dw, 'mixer_mlp', mixer_dw)
        _add_grads(db, 'mixer_mlp', mixer_db)
        # Attention sublayer, reversed.
        dy = self.mixer_attn.backward_post(dh)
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


def _truncated_normal_host(rng, shape, std):
    """Truncated normal samples on the host (rejection sampling)."""
    values = rng.standard_normal(shape) * std
    mask = np.abs(values) > 3 * std
    while np.any(mask):
        values[mask] = rng.standard_normal(int(np.sum(mask))) * std
        mask = np.abs(values) > 3 * std
    return values.astype(_host_np.float32)


class Recurloop(Module):
    """Recurloop language model (Feng et al., 2026) with XSA.

    The structure follows the paper and the authors' released
    inference code (reimplemented from the formulas, not copied):
    gated RMS-rescaled feedback into an asymmetric second stream,
    Dynamic HC routers around every sublayer, a random core initial
    state replicated to both streams with the prelude output
    entering only through the coupled decay/injection adapter, and
    a ``C`` readout through a two-stream coda summed before one
    final norm. XSA in attention is our addition.

    Defaults are the ~0.1B configuration chosen for Kaggle training:
    embed_dim 1024, heads 8 (head_dim 128), hidden 4096, shape
    (2, 2, 2), core iterations T=8, feedback strength 0.3, vocab
    16384. The exact parameter count is reported by
    :meth:`num_parameters`.

    Forward runs ``num_passes`` passes over the sequence. Pass 1 has
    zero feedback; pass k > 1 feeds the shifted final hidden states
    of pass k - 1 back into the input streams. Feedback is zero at
    position 0, where the current token is ``begin_token_id``, and
    where the previous token is ``end_token_id`` (document
    boundaries). The returned logits are from the last pass;
    training losses apply from pass 2 onward (see ``torch_impl``),
    and :meth:`backward` accepts either one gradient array (last
    pass) or a list with one entry per pass (``None`` for pass 1).

    The core initial state of each pass is sampled as
    ``trunc_normal(std=sqrt(2/(5d)))``. By default the seed follows
    the official protocol ``42 + 100003*update + 101*rank +
    1009*pass_index`` so training steps see fresh states while
    evaluation (``update=0``) is deterministic. Explicit
    ``initial_states`` (one array per pass, or a single array
    reused) override sampling, which is how the hcrot/PyTorch
    equivalence test pins the two implementations together.

    Generation is full-recompute: each new token reruns all passes
    over the whole prefix with the initial states extended by one
    sampled column per step, so the cross-token state is always the
    exact training-time quantity. There is no KV cache; per-pass
    caches would be needed for incremental decoding.
    """

    def __init__(self,
                 vocab_size: int = 16384,
                 embed_dim: int = 1024,
                 num_heads: int = 8,
                 prelude_layers: int = 2,
                 core_layers: int = 2,
                 coda_layers: int = 2,
                 hidden_dim: Optional[int] = 4096,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0,
                 core_iterations: int = 8,
                 backprop_iterations: int = 4,
                 feedback_strength: float = 0.3,
                 exclusive: bool = True,
                 norm_eps: float = 1e-5,
                 begin_token_id: int = 0,
                 end_token_id: int = 4
        ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.prelude_layers = prelude_layers
        self.core_layers = core_layers
        self.coda_layers = coda_layers
        self.hidden_dim = hidden_dim if hidden_dim is not None else 4 * embed_dim
        self.core_iterations = core_iterations
        self.backprop_iterations = backprop_iterations
        self.feedback_strength = feedback_strength
        self.exclusive = exclusive
        self.norm_eps = norm_eps
        self.begin_token_id = begin_token_id
        self.end_token_id = end_token_id
        # Official embedding scale is 1.0 (no sqrt(d) factor).
        self.embedding_scale = 1.0

        def make_recur_blocks(count):
            return ModuleList([
                RecurBlock(embed_dim, num_heads, hidden_dim=self.hidden_dim,
                           max_seq_len=max_seq_len, rope_base=rope_base,
                           exclusive=exclusive, norm_eps=norm_eps)
                for _ in range(count)
            ])

        self.token_embedding = Embedding(vocab_size, embed_dim)
        self.feedback = FeedbackGate(embed_dim, eps=norm_eps)
        self.prelude = make_recur_blocks(prelude_layers)
        self.ln_prelude = RMSNorm(embed_dim, eps=norm_eps)
        self.core = make_recur_blocks(core_layers)
        self.injection = Injection(embed_dim)
        self.readout = Linear(embed_dim, embed_dim, bias=False)
        self.coda = make_recur_blocks(coda_layers)
        self.ln_f = RMSNorm(embed_dim, eps=norm_eps)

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
            'norm_eps': self.norm_eps,
            'begin_token_id': self.begin_token_id,
            'end_token_id': self.end_token_id,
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
                if name.endswith('out_proj.weight') or name.endswith('mlp.proj.weight'):
                    value = self._truncated_normal(tuple(param.shape), out_std)
                elif 'mixer' in name:
                    # Keep the router identity start; only the small
                    # dynamic projections are resampled.
                    if name.endswith('dynamic_alpha_fn') or \
                            name.endswith('dynamic_beta_fn'):
                        value = self._truncated_normal(tuple(param.shape), 0.01)
                    else:
                        continue
                elif 'norm' in name and name.endswith('.weight'):
                    value = np.ones(tuple(param.shape))
                elif name.endswith('.bias'):
                    value = np.zeros(tuple(param.shape))
                else:
                    value = self._truncated_normal(tuple(param.shape), std)
                module_name, param_name = name.rsplit('.', 1)
                block.get_submodule(module_name).__setattr__(
                    param_name, Parameter(value))

        self.token_embedding.weight = Parameter(
            self._truncated_normal(tuple(self.token_embedding.weight.shape), std))
        for name, param in list(self.feedback.named_parameters()):
            value = self._truncated_normal(tuple(param.shape), std)
            module_name, param_name = name.rsplit('.', 1)
            self.feedback.get_submodule(module_name).__setattr__(
                param_name, Parameter(value))
        self.injection.B = Parameter(
            self._truncated_normal(tuple(self.injection.B.shape), std))
        self.readout.weight = Parameter(
            self._truncated_normal(tuple(self.readout.weight.shape), std))
        for blocks in (self.prelude, self.core, self.coda):
            for block in blocks:
                reset_block(block)
        self.ln_prelude.weight = Parameter(
            np.ones(tuple(self.ln_prelude.weight.shape)))
        self.ln_f.weight = Parameter(np.ones(tuple(self.ln_f.weight.shape)))

    # ------------------------------------------------------------------
    # Initial state
    # ------------------------------------------------------------------

    def sample_initial_state(self, shape, rng=None):
        """One pass of core initial state, shape (bsz, seq, D)."""
        std = math.sqrt(2 / (5 * self.embed_dim))
        rng = rng if rng is not None else _host_np.random.default_rng()
        return _truncated_normal_host(rng, shape, std)

    def _initial_state_for_pass(self, shape, pass_index, update, rank,
                                initial_states):
        if initial_states is not None:
            if isinstance(initial_states, (list, tuple)):
                return initial_states[pass_index]
            return initial_states
        # Official seeding protocol: fresh state per update/pass/rank,
        # deterministic for a fixed update (evaluation).
        seed = 42 + 100003 * int(update) + 101 * int(rank) + 1009 * pass_index
        rng = _host_np.random.default_rng(seed)
        return self.sample_initial_state(shape, rng=rng)

    def _boundary_mask(self, tokens):
        """Feedback multiplier (bsz, seq, 1): 0 at document boundaries."""
        tokens_host = _host_np.asarray(tokens)
        mask = _host_np.ones(tokens_host.shape + (1,), dtype=_host_np.float32)
        mask[:, 0] = 0.0
        if tokens_host.shape[1] > 1:
            # Previous token ended a document, or this token starts one.
            boundary = (tokens_host[:, :-1] == self.end_token_id) | \
                (tokens_host[:, 1:] == self.begin_token_id)
            mask[:, 1:, 0] = _host_np.where(boundary, 0.0, 1.0)
        return mask

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _run_pass(self, tokens, prev_h, feedback_mask, start_pos,
                  initial_state):
        """One pass; returns (logits, final_hidden, cache dict)."""
        cache = {}
        e = self.token_embedding(tokens) * self.embedding_scale
        cache['embedding_snapshot'] = _snapshot_caches([self.token_embedding])
        cache['e'] = e
        if prev_h is None:
            # Pass 1 skips feedback entirely (second stream = e).
            a = np.zeros(tuple(e.shape))
            cache['feedback_snapshot'] = None
        else:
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
        p = self.ln_prelude(x)
        cache['ln_prelude_snapshot'] = _snapshot_caches([self.ln_prelude])
        cache['p'] = p

        # Core loop from the random initial state, replicated to both
        # streams; prelude information enters only via injection.
        init = np.asarray(initial_state)
        h = np.stack([init, init], axis=2)
        cache['core_snapshots'] = []
        cache['injection_snapshots'] = []
        for _ in range(self.core_iterations):
            h = self.injection(h, p)
            cache['injection_snapshots'].append(
                _snapshot_caches([self.injection]))
            snapshots = []
            for block in self.core:
                h = block(h, start_pos=start_pos)
                snapshots.append(_snapshot_caches([block]))
            cache['core_snapshots'].append(snapshots)
        cache['h_core'] = h

        y = self.readout(h)
        cache['readout_snapshot'] = _snapshot_caches([self.readout])
        cache['coda_snapshots'] = []
        for block in self.coda:
            y = block(y, start_pos=start_pos)
            cache['coda_snapshots'].append(_snapshot_caches([block]))
        summed = np.sum(y, axis=2)
        final_hidden = self.ln_f(summed)
        cache['ln_f_snapshot'] = _snapshot_caches([self.ln_f])
        cache['final_hidden'] = final_hidden
        logits = final_hidden @ self.token_embedding.weight.swapaxes(-1, -2)
        return logits, final_hidden, cache

    def forward(self,
                tokens,
                num_passes: int = 2,
                feedback_mask=None,
                start_pos: int = 0,
                return_all_passes: bool = False,
                update: int = 0,
                rank: int = 0,
                initial_states=None):
        """Logits from the last pass (or a list with return_all_passes).

        ``feedback_mask`` has shape (bsz, seq, 1) with 0 at document
        starts; when omitted it is derived from ``begin_token_id`` /
        ``end_token_id`` in ``tokens``. ``update``/``rank`` seed the
        per-pass core initial states; ``initial_states`` overrides
        them explicitly.
        """
        if num_passes < 1:
            raise ValueError('num_passes must be at least 1')
        self._num_passes = num_passes
        self._passes = []
        if feedback_mask is None:
            feedback_mask = self._boundary_mask(tokens)
        shape = tuple(_host_np.asarray(tokens).shape) + (self.embed_dim,)
        prev_h = None
        all_logits = []
        logits = None
        for pass_index in range(num_passes):
            initial_state = self._initial_state_for_pass(
                shape, pass_index, update, rank, initial_states)
            logits, prev_h, cache = self._run_pass(
                tokens, prev_h, feedback_mask, start_pos, initial_state)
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

            _restore_caches(cache['ln_f_snapshot'])
            d_summed, ln_f_dw, _ = self.ln_f.backward(d_final)
            _add_grads(dw, 'ln_f', {'weight': ln_f_dw})
            # Stream sum: both streams receive the same gradient.
            d_y = np.stack([d_summed, d_summed], axis=2)
            for i in reversed(range(self.coda_layers)):
                _restore_caches(cache['coda_snapshots'][i])
                d_y, block_dw, block_db = self.coda[i].backward(d_y)
                _add_grads(dw, f'coda.{i}', block_dw)
                _add_grads(db, f'coda.{i}', block_db)
            _restore_caches(cache['readout_snapshot'])
            d_h, readout_dw, _ = self.readout.backward(d_y)
            _add_grads(dw, 'readout', {'weight': readout_dw})

            # Core iterations, truncated to the last backprop_iterations.
            # The injection path of kept iterations still reaches the
            # prelude through p; the boundary state gradient is dropped.
            d_p = np.zeros(tuple(cache['p'].shape))
            first_kept = max(0, self.core_iterations - self.backprop_iterations)
            for iteration in reversed(range(first_kept, self.core_iterations)):
                for i in reversed(range(self.core_layers)):
                    _restore_caches(cache['core_snapshots'][iteration][i])
                    d_h, block_dw, block_db = self.core[i].backward(d_h)
                    _add_grads(dw, f'core.{i}', block_dw)
                    _add_grads(db, f'core.{i}', block_db)
                _restore_caches(cache['injection_snapshots'][iteration])
                d_h, d_p_iter, injection_dw, _ = self.injection.backward(d_h)
                _add_grads(dw, 'injection', injection_dw)
                d_p = d_p + d_p_iter

            _restore_caches(cache['ln_prelude_snapshot'])
            d_x, ln_prelude_dw, _ = self.ln_prelude.backward(d_p)
            _add_grads(dw, 'ln_prelude', {'weight': ln_prelude_dw})
            for i in reversed(range(self.prelude_layers)):
                _restore_caches(cache['prelude_snapshots'][i])
                d_x, block_dw, block_db = self.prelude[i].backward(d_x)
                _add_grads(dw, f'prelude.{i}', block_dw)
                _add_grads(db, f'prelude.{i}', block_db)

            # Streams: [e, e + alpha a].
            d_e = d_x[:, :, 0] + d_x[:, :, 1]
            d_shifted = None
            if cache['feedback_snapshot'] is not None:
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
            if pass_index > 0 and d_shifted is not None:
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
                 repetition_penalty: float = 1.0,
                 eos_token_id: Optional[int] = None,
                 rng: Optional[_host_np.random.Generator] = None):
        """Generate by full recompute over the growing prefix.

        Every step reruns all passes, so position t always receives
        feedback from the exact final hidden state of position t - 1
        in the previous pass. Core initial states are sampled once
        for the prompt and extended by one column per generated
        token, keeping earlier positions fixed. ``temperature=0``
        is greedy decoding. ``repetition_penalty`` above 1 applies
        the CTRL penalty to tokens already in each sequence;
        1.0 (the default) disables it.
        """
        if repetition_penalty <= 0:
            raise ValueError('repetition_penalty must be positive')
        was_training = self.training
        self.eval()
        try:
            tokens = _host_np.array(tokens, dtype=_host_np.int64)
            if tokens.ndim == 1:
                tokens = tokens[None, :]
            rng = rng if rng is not None else _host_np.random.default_rng()
            shape = tokens.shape + (self.embed_dim,)
            initial_states = [
                self.sample_initial_state(shape, rng=rng)
                for _ in range(num_passes)
            ]
            for _ in range(max_new_tokens):
                logits = _host_np.asarray(
                    self(tokens, num_passes=num_passes,
                         initial_states=initial_states))[:, -1, :]
                if repetition_penalty != 1.0:
                    # CTRL penalty, host-side so both backends share
                    # it: divide positive logits of seen tokens by
                    # the penalty, multiply negative ones.
                    logits = logits.astype(_host_np.float64, copy=True)
                    for row in range(tokens.shape[0]):
                        seen = _host_np.unique(tokens[row])
                        values = logits[row, seen]
                        logits[row, seen] = _host_np.where(
                            values > 0,
                            values / repetition_penalty,
                            values * repetition_penalty)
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
                column_shape = (tokens.shape[0], 1, self.embed_dim)
                initial_states = [
                    _host_np.concatenate(
                        [state, self.sample_initial_state(column_shape, rng=rng)],
                        axis=1)
                    for state in initial_states
                ]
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
