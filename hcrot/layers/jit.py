# JiT — "Just image Transformers" hcrot 이식 (mini)
#
# 참조: Tianhong Li & Kaiming He, "Back to Basics: Let Denoising Generative
# Models Denoise" (arXiv 2511.13720). PyTorch 원본: github.com/LTH14/JiT
#
# 핵심: 네트워크가 노이즈 ε이 아니라 **클린 데이터 x̂₀ 자체**를 예측한다.
#   forward  : z = t·x₀ + (1−t)·(noise_scale·ε),  t ~ sigmoid(N(P_mean, P_std))
#   네트워크 : x̂₀ = JiTModel(z, t, cond)
#   손실     : v = (x₀ − z)/(1−t),  v̂ = (x̂₀ − z)/(1−t),  MSE — x₀-MSE의 1/(1−t)² 재가중치
#              (손실·v 계산은 노트북에서 — 모듈은 예측만 담당)
#   샘플링   : t를 0→1로 가는 확률흐름 ODE 오일러 적분 (스케줄러 불필요)
#
# hcrot-mini 단순화 (원본 대비):
#   - RoPE·QK-norm 생략 — 고정 2D sincos pos-embed만 사용
#   - in-context 토큰 생략 — 조건은 adaLN 단일 경로
#   - 클래스 라벨 대신 (B, cond_dim) 연속 임베딩(CLIP 등) 조건
import math
from typing import Dict, Tuple

from hcrot._backend import np
from numpy.typing import NDArray

from .module import Module, ModuleList, Parameter
from .layer import Linear
from .activation import SiLU, MultiHeadAttention


def _sincos_1d(dim: int, positions: NDArray) -> NDArray:
    """1D sincos 임베딩 — positions (L,) → (L, dim). dim은 짝수."""
    omega = np.arange(dim // 2, dtype=np.float32) / (dim / 2.0)
    omega = (1.0 / (10000.0 ** omega)).astype(np.float32)
    out = positions[:, None].astype(np.float32) * omega[None]
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def _sincos_2d(dim: int, grid: int) -> NDArray:
    """2D 그리드 pos-embed — (grid², dim). 토큰 순서는 patchify의 행 우선 순서와 동일."""
    idx = np.arange(grid, dtype=np.float32)
    h = np.repeat(idx, grid)   # 행 인덱스 — 토큰 n의 row = n // grid
    w = np.tile(idx, grid)     # 열 인덱스 — 토큰 n의 col = n % grid
    return np.concatenate([_sincos_1d(dim // 2, h), _sincos_1d(dim // 2, w)],
                          axis=1).astype(np.float32)


class RMSNorm(Module):
    """y = w ⊙ (x / sqrt(mean(x²) + eps)) — JiT 원본의 norm (hcrot 기존 LayerNorm 대비 파라미터 절반)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = Parameter(np.ones(dim))

    def forward(self, x: NDArray) -> NDArray:
        self.x = x
        self.r = np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + self.eps)
        self.u = x / self.r
        return self.u * self.weight

    def backward(self, dz: NDArray) -> Tuple[NDArray, NDArray]:
        g = dz * self.weight                       # (..., D)
        gu = np.mean(g * self.u, axis=-1, keepdims=True)   # 평균 — RMSNorm의 어주인트
        dx = (g - self.u * gu) / self.r
        dw = np.sum(dz * self.u, axis=tuple(range(dz.ndim - 1)))
        return dx, dw


class SwiGLU(Module):
    """y = w3( silu(w1(x)) * w2(x) ) — JiT 원본 SwiGLUFFN과 동일 (hidden 2/3 축소 규칙 포함)."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        hidden = int(hidden_dim * 2 / 3)   # JiT 관례: nominal hidden의 2/3
        self.w1 = Linear(dim, hidden)
        self.w2 = Linear(dim, hidden)
        self.w3 = Linear(hidden, dim)
        self.silu = SiLU()

    def forward(self, x: NDArray) -> NDArray:
        a = self.w1(x)
        b = self.w2(x)
        s = self.silu(a)
        self.b = b
        self.s = s
        return self.w3(s * b)

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dh, dw3, db3 = self.w3.backward(dz)
        da = self.silu.backward(dh * self.b)
        db = dh * self.s
        dx2, dw2, db2 = self.w2.backward(db)
        dx1, dw1, db1 = self.w1.backward(da)
        dw = {'w1.weight': dw1, 'w2.weight': dw2, 'w3.weight': dw3}
        db = {'w1.bias': db1, 'w2.bias': db2, 'w3.bias': db3}
        return dx1 + dx2, dw, db


class JiTBlock(Module):
    """pre-RMSNorm + adaLN-zero 블록 — DiT식 6-way shift/scale/gate 조건화.

    forward:  x ← x + gate_msa·Attn(modulate(norm1(x), shift/scale_msa))
              x ← x + gate_mlp·MLP(modulate(norm2(x), shift/scale_mlp))
    ada_ln·six 순서는 JiT 원본 그대로: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.dim = dim
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, batch_first=True)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))
        self.silu_c = SiLU()
        self.ada_ln = Linear(dim, 6 * dim)
        # adaLN-zero 초기화 — 초기 블록이 항등이 되어 학습 초반을 안정화 (DiT/JiT 관례)
        self.ada_ln.weight = Parameter(np.zeros((dim, 6 * dim)))
        self.ada_ln.bias = Parameter(np.zeros((1, 6 * dim)))

    def forward(self, x: NDArray, c: NDArray) -> NDArray:
        # c: (B, D) 조건 벡터 — 시간·텍스트 임베딩의 합
        six = self.ada_ln(self.silu_c(c))            # (B, 6D)
        b6 = six.reshape(six.shape[0], 6, self.dim)
        self.shift_msa, self.scale_msa, self.gate_msa, \
            self.shift_mlp, self.scale_mlp, self.gate_mlp = [b6[:, i] for i in range(6)]

        self.h1 = self.norm1(x)
        m1 = self.h1 * (1 + self.scale_msa[:, None]) + self.shift_msa[:, None]
        self.a = self.attn(m1, m1, m1)              # (B, N, D) — 양방향 self-attention
        x1 = x + self.gate_msa[:, None] * self.a

        self.h2 = self.norm2(x1)
        m2 = self.h2 * (1 + self.scale_mlp[:, None]) + self.shift_mlp[:, None]
        self.f = self.mlp(m2)
        return x1 + self.gate_mlp[:, None] * self.f

    def backward(self, dz: NDArray) -> Tuple[NDArray, NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dw, db = {}, {}

        # ── FFN 분기: x2 = x1 + gate_mlp * f ─────────────────────────
        df = dz * self.gate_mlp[:, None]
        dgate_mlp = np.sum(dz * self.f, axis=1)
        dm2, dw_mlp, db_mlp = self.mlp.backward(df)
        dh2 = dm2 * (1 + self.scale_mlp[:, None])
        dscale_mlp = np.sum(dm2 * self.h2, axis=1)
        dshift_mlp = np.sum(dm2, axis=1)
        dx1_, dw_n2 = self.norm2.backward(dh2)
        dw['norm2.weight'] = dw_n2
        dx1 = dz + dx1_

        # ── attn 분기: x1 = x + gate_msa * a ────────────────────────
        da = dx1 * self.gate_msa[:, None]
        dgate_msa = np.sum(dx1 * self.a, axis=1)
        (dq, dk, dv), dw_attn, db_attn = self.attn.backward(da)
        dm1 = dq + dk + dv
        dh1 = dm1 * (1 + self.scale_msa[:, None])
        dscale_msa = np.sum(dm1 * self.h1, axis=1)
        dshift_msa = np.sum(dm1, axis=1)
        dx_, dw_n1 = self.norm1.backward(dh1)
        dw['norm1.weight'] = dw_n1
        dx = dx1 + dx_

        # ── 조건 경로: six = ada_ln(silu(c)) ─────────────────────────
        dsix = np.concatenate(
            [dshift_msa, dscale_msa, dgate_msa, dshift_mlp, dscale_mlp, dgate_mlp], axis=1)
        dc_pre, dw_ada, db_ada = self.ada_ln.backward(dsix)
        dc = self.silu_c.backward(dc_pre)

        dw['ada_ln.weight'] = dw_ada
        db['ada_ln.bias'] = db_ada
        for k, v in dw_attn.items():
            dw[f'attn.{k}'] = v
        for k, v in db_attn.items():
            db[f'attn.{k}'] = v
        for k, v in dw_mlp.items():
            dw[f'mlp.{k}'] = v
        for k, v in db_mlp.items():
            db[f'mlp.{k}'] = v
        return dx, dc, dw, db


class TimestepEmbedder(Module):
    """sinusoidal(t) → Linear → SiLU → Linear. JiT 원본과 동일한 규격 (max_period 10000).
    t는 JiT 규약상 (0, 1) 범위 — t=1이 클린, t=0이 순수 노이즈."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp1 = Linear(frequency_embedding_size, hidden_size)
        self.silu = SiLU()
        self.mlp2 = Linear(hidden_size, hidden_size)

    def timestep_embedding(self, t: NDArray, max_period: float = 10000.0) -> NDArray:
        half = self.frequency_embedding_size // 2
        freqs = np.exp(-math.log(max_period) * np.arange(half, dtype=np.float32) / half)
        args = t[:, None].astype(np.float32) * freqs[None]
        embedding = np.concatenate([np.cos(args), np.sin(args)], axis=-1)
        if self.frequency_embedding_size % 2:
            embedding = np.concatenate(
                [embedding, np.zeros_like(embedding[:, :1])], axis=-1)
        return embedding

    def forward(self, t: NDArray) -> NDArray:
        t_freq = self.timestep_embedding(t)
        return self.mlp2(self.silu(self.mlp1(t_freq)))

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        d1, dw2, db2 = self.mlp2.backward(dz)
        d0 = self.silu.backward(d1)
        dt, dw1, db1 = self.mlp1.backward(d0)   # dt 기울기는 버림 — t는 상수 입력
        dw = {'mlp1.weight': dw1, 'mlp2.weight': dw2}
        db = {'mlp1.bias': db1, 'mlp2.bias': db2}
        return dt, dw, db


class CondEmbedder(Module):
    """연속 조건 임베딩 (B, cond_dim) → (B, D) — JiT의 클래스 라벨 대신 CLIP 텍스트 임베딩 등."""

    def __init__(self, cond_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = Linear(cond_dim, hidden_size)
        self.silu = SiLU()
        self.fc = Linear(hidden_size, hidden_size)

    def forward(self, y: NDArray) -> NDArray:
        return self.fc(self.silu(self.proj(y)))

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        d1, dw2, db2 = self.fc.backward(dz)
        d0 = self.silu.backward(d1)
        dy, dw1, db1 = self.proj.backward(d0)
        dw = {'proj.weight': dw1, 'fc.weight': dw2}
        db = {'proj.bias': db1, 'fc.bias': db2}
        return dy, dw, db


class PatchEmbed(Module):
    """패치 벡터 (B, N, P·P·C) → Linear(Pd→bottleneck) → Linear(bottleneck→D).
    JiT 원본의 BottleneckPatchEmbed(conv → 1×1 conv)와 동치 — 저차원 병목이 핵심."""

    def __init__(self, patch_dim: int, bottleneck_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.proj1 = Linear(patch_dim, bottleneck_dim)
        self.proj2 = Linear(bottleneck_dim, embed_dim)

    def forward(self, x: NDArray) -> NDArray:
        return self.proj2(self.proj1(x))

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        d1, dw2, db2 = self.proj2.backward(dz)
        dx, dw1, db1 = self.proj1.backward(d1)
        dw = {'proj1.weight': dw1, 'proj2.weight': dw2}
        db = {'proj1.bias': db1, 'proj2.bias': db2}
        return dx, dw, db


class FinalLayer(Module):
    """RMSNorm → modulate(shift, scale) → Linear(D → P·P·C). adaLN·linear 모두 zero-init."""

    def __init__(self, hidden_size: int, patch_dim: int) -> None:
        super().__init__()
        self.dim = hidden_size
        self.norm_final = RMSNorm(hidden_size)
        self.linear = Linear(hidden_size, patch_dim)
        self.silu_c = SiLU()
        self.ada_ln = Linear(hidden_size, 2 * hidden_size)
        # zero-init — 초기 x̂₀ = 0 (v̂ = −z/(1−t)에서 출발)
        self.linear.weight = Parameter(np.zeros((hidden_size, patch_dim)))
        self.linear.bias = Parameter(np.zeros((1, patch_dim)))
        self.ada_ln.weight = Parameter(np.zeros((hidden_size, 2 * hidden_size)))
        self.ada_ln.bias = Parameter(np.zeros((1, 2 * hidden_size)))

    def forward(self, x: NDArray, c: NDArray) -> NDArray:
        two = self.ada_ln(self.silu_c(c))            # (B, 2D)
        self.shift = two[:, :self.dim]
        self.scale = two[:, self.dim:]
        self.h = self.norm_final(x)
        m = self.h * (1 + self.scale[:, None]) + self.shift[:, None]
        return self.linear(m)

    def backward(self, dz: NDArray) -> Tuple[NDArray, NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dm, dw_l, db_l = self.linear.backward(dz)
        dh = dm * (1 + self.scale[:, None])
        dscale = np.sum(dm * self.h, axis=1)
        dshift = np.sum(dm, axis=1)
        dx, dw_n = self.norm_final.backward(dh)
        dtwo = np.concatenate([dshift, dscale], axis=1)
        dc_pre, dw_a, db_a = self.ada_ln.backward(dtwo)
        dc = self.silu_c.backward(dc_pre)
        dw = {'norm_final.weight': dw_n, 'linear.weight': dw_l, 'ada_ln.weight': dw_a}
        db = {'linear.bias': db_l, 'ada_ln.bias': db_a}
        return dx, dc, dw, db


class JiTModel(Module):
    """Just image Transformer (hcrot-mini).

    forward(z, t, y) → x̂₀:
        z (B, C, H, W) 노이즈 섞인 입력 · t (B,) ∈ (0,1) — 1이 클린 · y (B, cond_dim) 조건
    패치화 → 병목 임베딩 → 고정 sincos pos-embed → adaLN-zero 블록 × depth → 헤드.
    계산 그래프에는 래퍼의 자식으로서 이 모듈 하나만 기록되고(얕은 Module 래퍼 필요),
    backward가 전 서브트리를 직접 순회한다 (hcrot 관례 — UNetModel/GPTBlock와 동일 방식).
    """

    def __init__(self, img_size: int, patch_size: int, in_channels: int = 3,
                 hidden_size: int = 256, depth: int = 12, num_heads: int = 8,
                 mlp_ratio: float = 4.0, bottleneck_dim: int = 64, cond_dim: int = 512) -> None:
        super().__init__()
        assert img_size % patch_size == 0, 'img_size는 patch_size로 나누어떨어져야 함'
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.dim = hidden_size
        grid = img_size // patch_size
        self.grid = grid
        self.num_patches = grid * grid
        self.patch_dim = patch_size * patch_size * in_channels

        self.patch_embed = PatchEmbed(self.patch_dim, bottleneck_dim, hidden_size)
        self.pos_embed = _sincos_2d(hidden_size, grid)   # (N, D) fp32 고정 — 학습 대상 아님
        self.blocks = ModuleList([JiTBlock(hidden_size, num_heads, mlp_ratio)
                                  for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, self.patch_dim)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = CondEmbedder(cond_dim, hidden_size)

    def patchify(self, z: NDArray) -> NDArray:
        """(B, C, H, W) → (B, N, P·P·C) — 토큰 n은 (row n//g, col n%g) 패치."""
        B, C, H, W = z.shape
        p, g = self.patch_size, self.grid
        x = z.reshape(B, C, g, p, g, p).transpose(0, 2, 4, 1, 3, 5)  # (B, g, g, C, p, p)
        return x.reshape(B, g * g, C * p * p)

    def unpatchify(self, x: NDArray) -> NDArray:
        """(B, N, P·P·C) → (B, C, H, W) — patchify의 역변환."""
        B, N, Pd = x.shape
        p, g, C = self.patch_size, self.grid, self.in_channels
        x = x.reshape(B, g, g, C, p, p).transpose(0, 3, 1, 4, 2, 5)  # (B, C, g, p, g, p)
        return x.reshape(B, C, g * p, g * p)

    def forward(self, z: NDArray, t: NDArray, y: NDArray) -> NDArray:
        tokens = self.patchify(z)
        x = self.patch_embed(tokens) + self.pos_embed[None]
        c = self.t_embedder(t) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        out = self.final_layer(x, c)
        return self.unpatchify(out)

    def backward(self, dz: NDArray) -> Tuple[None, None, Dict[str, NDArray], Dict[str, NDArray]]:
        """dz: x̂₀에 대한 손실 기울기 (B, C, H, W). 반환 (dx입력 무시, dc 무시, dw, db).
        dw/db 키는 이 모듈 기준 상대 경로('blocks.0.attn.q_proj_weight' 등)."""
        dw, db = {}, {}

        # 헤드 — unpatchify는 축 치환이라 patchify가 곧 어주인트(adjoint)
        dx, dc, dw_f, db_f = self.final_layer.backward(self.patchify(dz))
        for k, v in dw_f.items():
            dw[f'final_layer.{k}'] = v
        for k, v in db_f.items():
            db[f'final_layer.{k}'] = v

        # 블록 — 역방향 순회, 조건 기울기 dc는 전 블록에 걸쳐 누적
        for i in reversed(range(len(self.blocks))):
            dx, dcb, dwb, dbb = self.blocks[i].backward(dx)
            dc = dc + dcb
            prefix = f'blocks.{i}.'
            for k, v in dwb.items():
                dw[prefix + k] = v
            for k, v in dbb.items():
                db[prefix + k] = v

        # 패치 임베딩 — pos-embed 덧셈은 상수라 기울기가 그대로 통과
        _, dw_pe, db_pe = self.patch_embed.backward(dx)
        for k, v in dw_pe.items():
            dw[f'patch_embed.{k}'] = v
        for k, v in db_pe.items():
            db[f'patch_embed.{k}'] = v

        # 조건 분리 — c = t_emb + y_emb이므로 양쪽 모두 dc 전체를 받는다
        _, dw_t, db_t = self.t_embedder.backward(dc)
        for k, v in dw_t.items():
            dw[f't_embedder.{k}'] = v
        for k, v in db_t.items():
            db[f't_embedder.{k}'] = v
        _, dw_y, db_y = self.y_embedder.backward(dc)
        for k, v in dw_y.items():
            dw[f'y_embedder.{k}'] = v
        for k, v in db_y.items():
            db[f'y_embedder.{k}'] = v

        return None, None, dw, db
