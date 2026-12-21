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
