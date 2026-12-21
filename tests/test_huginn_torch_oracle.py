"""Oracle tests: compare hcrot modules against PyTorch autograd.

PyTorch is only a test oracle here; hcrot itself does not depend on it.
The whole module is skipped when torch is not installed. Run with:

    python -m unittest tests.test_huginn_torch_oracle -v

Note the weight-layout difference: hcrot Linear stores weight as
(in_features, out_features), PyTorch nn.Linear as
(out_features, in_features), so oracle code transposes where needed.
"""

import math
import unittest

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from hcrot import layers
from hcrot.backend import set_backend
from hcrot.layers import Parameter


def to_torch(arr, requires_grad=False):
    return torch.tensor(np.array(arr, dtype=np.float64), requires_grad=requires_grad)


@unittest.skipUnless(torch is not None, 'torch is not installed')
class TorchOracleTestCase(unittest.TestCase):
    def setUp(self):
        set_backend('numpy')
        self.rng = np.random.default_rng(7)

    def assert_close(self, hcrot_value, torch_value, atol=1e-10):
        self.assertTrue(
            np.allclose(hcrot_value, torch_value.detach().numpy(), rtol=1e-9, atol=atol),
            f'max abs error: {np.max(np.abs(hcrot_value - torch_value.detach().numpy()))}',
        )


class TestRMSNormOracle(TorchOracleTestCase):
    def test_forward_backward(self):
        norm = layers.RMSNorm(8, eps=1e-6)
        norm.weight = Parameter(self.rng.standard_normal(8))
        x = self.rng.standard_normal((2, 3, 8))
        dz = self.rng.standard_normal(x.shape)

        y = norm(x)
        dx, dw, _ = norm.backward(dz)

        x_t = to_torch(x, requires_grad=True)
        w_t = to_torch(norm.weight, requires_grad=True)
        y_t = F.rms_norm(x_t, (8,), w_t, 1e-6)
        y_t.backward(to_torch(dz))

        self.assert_close(y, y_t)
        self.assert_close(dx, x_t.grad)
        self.assert_close(dw, w_t.grad)


class TestRotaryEmbeddingOracle(TorchOracleTestCase):
    def test_forward_backward(self):
        head_dim, base, start_pos = 8, 50000.0, 3
        rope = layers.RotaryEmbedding(head_dim, base=base)
        x = self.rng.standard_normal((2, 4, 5, head_dim))
        dz = self.rng.standard_normal(x.shape)

        y = rope(x, start_pos=start_pos)
        dx = rope.backward(dz)

        # Independent oracle: build cos/sin in float64 and let autograd
        # differentiate the rotate_half formula.
        theta = base ** (-2 * torch.arange(head_dim // 2, dtype=torch.float64) / head_dim)
        positions = torch.arange(start_pos, start_pos + x.shape[-2], dtype=torch.float64)
        angles = positions[:, None] * theta[None, :]
        cos = torch.cat([angles.cos()] * 2, dim=-1)
        sin = torch.cat([angles.sin()] * 2, dim=-1)

        x_t = to_torch(x, requires_grad=True)
        half = head_dim // 2
        rotated_half = torch.cat([-x_t[..., half:], x_t[..., :half]], dim=-1)
        y_t = x_t * cos + rotated_half * sin
        y_t.backward(to_torch(dz))

        # hcrot caches cos/sin in float32, hence the looser tolerance.
        self.assert_close(y, y_t, atol=1e-6)
        self.assert_close(dx, x_t.grad, atol=1e-6)


class TestSwiGLUOracle(TorchOracleTestCase):
    def test_forward_backward(self):
        mlp = layers.SwiGLU(4, hidden_dim=6)
        x = self.rng.standard_normal((2, 3, 4))
        dz = self.rng.standard_normal(x.shape)

        y = mlp(x)
        dx, dw, _ = mlp.backward(dz)

        x_t = to_torch(x, requires_grad=True)
        params_t = {
            name: to_torch(param, requires_grad=True)
            for name, param in mlp.named_parameters()
        }
        hidden = F.silu(x_t @ params_t['gate_proj.weight']) * (x_t @ params_t['up_proj.weight'])
        y_t = hidden @ params_t['down_proj.weight']
        y_t.backward(to_torch(dz))

        self.assert_close(y, y_t)
        self.assert_close(dx, x_t.grad)
        for name, param_t in params_t.items():
            self.assert_close(dw[name], param_t.grad)


class TestLinearWithoutBiasOracle(TorchOracleTestCase):
    def test_forward_backward(self):
        linear = layers.Linear(4, 3, bias=False)
        x = self.rng.standard_normal((2, 5, 4))
        dz = self.rng.standard_normal((2, 5, 3))

        y = linear(x)
        dx, dw, _ = linear.backward(dz)

        x_t = to_torch(x, requires_grad=True)
        w_t = to_torch(linear.weight, requires_grad=True)
        y_t = F.linear(x_t, w_t.T)  # torch layout is (out, in)
        y_t.backward(to_torch(dz))

        self.assert_close(y, y_t)
        self.assert_close(dx, x_t.grad)
        self.assert_close(dw, w_t.grad)


class TestComposedChainOracle(TorchOracleTestCase):
    def test_rmsnorm_swiglu_residual_chain(self):
        # A miniature sandwich-style chain, checked end to end. This is
        # the pattern the oracle approach scales to for full blocks.
        norm = layers.RMSNorm(8)
        norm.weight = Parameter(self.rng.standard_normal(8))
        mlp = layers.SwiGLU(8, hidden_dim=16)
        x = self.rng.standard_normal((2, 5, 8))
        dz = self.rng.standard_normal(x.shape)

        y = x + mlp(norm(x))
        d_mlp_out = dz
        dx_mlp, dw_mlp, _ = mlp.backward(d_mlp_out)
        dx_norm, dw_norm, _ = norm.backward(dx_mlp)
        dx = dz + dx_norm

        x_t = to_torch(x, requires_grad=True)
        w_norm_t = to_torch(norm.weight, requires_grad=True)
        params_t = {
            name: to_torch(param, requires_grad=True)
            for name, param in mlp.named_parameters()
        }
        normed = F.rms_norm(x_t, (8,), w_norm_t, 1e-6)
        hidden = F.silu(normed @ params_t['gate_proj.weight']) * (normed @ params_t['up_proj.weight'])
        y_t = x_t + hidden @ params_t['down_proj.weight']
        y_t.backward(to_torch(dz))

        self.assert_close(y, y_t)
        self.assert_close(dx, x_t.grad)
        self.assert_close(dw_norm, w_norm_t.grad)
        for name, param_t in params_t.items():
            self.assert_close(dw_mlp[name], param_t.grad)


def rope_torch(x, start_pos=0, base=50000.0):
    """Half-split RoPE in float64, independent of the hcrot tables."""
    head_dim = x.shape[-1]
    theta = base ** (-2 * torch.arange(head_dim // 2, dtype=torch.float64) / head_dim)
    positions = torch.arange(start_pos, start_pos + x.shape[-2], dtype=torch.float64)
    angles = positions[:, None] * theta[None, :]
    cos = torch.cat([angles.cos()] * 2, dim=-1)
    sin = torch.cat([angles.sin()] * 2, dim=-1)
    half = head_dim // 2
    rotated_half = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated_half * sin


def attention_torch(x_t, params_t, num_heads, start_pos=0):
    bsz, seq, embed_dim = x_t.shape
    head_dim = embed_dim // num_heads

    def split(t):
        return t.reshape(bsz, seq, num_heads, head_dim).transpose(1, 2)

    q = rope_torch(split(x_t @ params_t['q_proj.weight'] + params_t['q_proj.bias']), start_pos)
    k = rope_torch(split(x_t @ params_t['k_proj.weight'] + params_t['k_proj.bias']), start_pos)
    v = split(x_t @ params_t['v_proj.weight'])
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    # Exclusive self attention: remove the component along self value.
    coeff = (attn * v).sum(-1, keepdim=True) / (v * v).sum(-1, keepdim=True).clamp(min=1e-20)
    attn = attn - coeff * v
    merged = attn.transpose(1, 2).reshape(bsz, seq, embed_dim)
    return merged @ params_t['out_proj.weight']


def sandwich_torch(x_t, params_t, num_heads):
    """Sandwich block from a flat parameter dict (block-local names)."""
    def rms_norm(t, weight):
        return F.rms_norm(t, (t.shape[-1],), weight, 1e-6)

    attn_params = {
        name[len('attn.'):]: param
        for name, param in params_t.items() if name.startswith('attn.')
    }
    h = rms_norm(
        x_t + attention_torch(rms_norm(x_t, params_t['norm1.weight']), attn_params, num_heads),
        params_t['norm2.weight'],
    )
    normed = rms_norm(h, params_t['norm3.weight'])
    hidden = (
        F.silu(normed @ params_t['mlp.gate_proj.weight'])
        * (normed @ params_t['mlp.up_proj.weight'])
    )
    return rms_norm(h + hidden @ params_t['mlp.down_proj.weight'], params_t['norm4.weight'])


class TestCausalSelfAttentionOracle(TorchOracleTestCase):
    def test_forward_backward(self):
        attn = layers.CausalSelfAttention(16, num_heads=4)
        x = self.rng.standard_normal((2, 5, 16))
        dz = self.rng.standard_normal(x.shape)

        y = attn(x, start_pos=3)
        dx, dw, db = attn.backward(dz)

        x_t = to_torch(x, requires_grad=True)
        params_t = {
            name: to_torch(param, requires_grad=True)
            for name, param in attn.named_parameters()
        }
        y_t = attention_torch(x_t, params_t, num_heads=4, start_pos=3)
        y_t.backward(to_torch(dz))

        # hcrot caches RoPE cos/sin in float32, hence the looser tolerance.
        self.assert_close(y, y_t, atol=1e-6)
        self.assert_close(dx, x_t.grad, atol=1e-6)
        for name, param_t in params_t.items():
            grad = dw[name] if name in dw else db[name]
            self.assert_close(grad, param_t.grad, atol=1e-6)


class TestSandwichBlockOracle(TorchOracleTestCase):
    def test_forward_backward(self):
        block = layers.SandwichBlock(16, num_heads=4, hidden_dim=32)
        x = self.rng.standard_normal((2, 5, 16))
        dz = self.rng.standard_normal(x.shape)

        y = block(x)
        dx, dw, db = block.backward(dz)

        x_t = to_torch(x, requires_grad=True)
        params_t = {
            name: to_torch(param, requires_grad=True)
            for name, param in block.named_parameters()
        }

        y_t = sandwich_torch(x_t, params_t, num_heads=4)
        y_t.backward(to_torch(dz))

        self.assert_close(y, y_t, atol=1e-6)
        self.assert_close(dx, x_t.grad, atol=1e-6)
        for name, param_t in params_t.items():
            grad = dw[name] if name in dw else db[name]
            self.assert_close(grad, param_t.grad, atol=1e-6)


class TestHuginnOracle(TorchOracleTestCase):
    def test_forward_backward_full_model(self):
        # Whole model reassembled in PyTorch: prelude, recurrent core
        # with input injection, shared ln_f, coda, tied head. Compared
        # at r=3 with full backprop (k >= r).
        model = layers.Huginn(vocab_size=20, embed_dim=16, num_heads=4,
                              hidden_dim=32, backprop_iterations=8)
        tokens = self.rng.integers(0, 20, (2, 4))
        initial_state = self.rng.standard_normal((2, 4, 16)) * 0.1

        logits = model(tokens, num_iterations=3, initial_state=initial_state)
        dz = self.rng.standard_normal(logits.shape)
        dw, db = model.backward(dz)

        params_t = {
            name: to_torch(param, requires_grad=True)
            for name, param in model.named_parameters()
        }

        def block_params(prefix):
            return {
                name[len(prefix) + 1:]: param
                for name, param in params_t.items()
                if name.startswith(prefix + '.')
            }

        def rms_norm(t, weight):
            return F.rms_norm(t, (t.shape[-1],), weight, 1e-6)

        embedding = params_t['token_embedding.weight']
        e = embedding[torch.as_tensor(tokens)] * math.sqrt(16)
        for i in range(model.prelude_layers):
            e = sandwich_torch(e, block_params(f'prelude.{i}'), num_heads=4)

        state = to_torch(initial_state)
        for _ in range(3):
            x = torch.cat([state, e], dim=-1) @ params_t['adapter.weight']
            for i in range(model.core_layers):
                x = sandwich_torch(x, block_params(f'core.{i}'), num_heads=4)
            state = x

        x = rms_norm(state, params_t['ln_f.weight'])
        for i in range(model.coda_layers):
            x = sandwich_torch(x, block_params(f'coda.{i}'), num_heads=4)
        x = rms_norm(x, params_t['ln_f.weight'])
        logits_t = x @ embedding.T
        logits_t.backward(to_torch(dz))

        self.assert_close(logits, logits_t, atol=1e-6)
        for name, param_t in params_t.items():
            grad = dw[name] if name in dw else db[name]
            self.assert_close(grad, param_t.grad, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
