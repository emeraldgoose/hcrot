"""SD 1.x VAE (KL-8x) — torch 구현.

hcrot 잠재 확산 실험용: 이미지 ↔ 잠재(4ch, 8× 축소) 변환만 담당 (학습은 hcrot JiT가).
가중치는 jinseokim/stable-diffusion-pytorch-data(data.v20221029.tar)의
vae_encoder.pt / vae_decoder.pt — 표준 SD1 VAE state_dict(nn.Sequential 키 체계).
아키텍처는 가중치 매니페스트(104+136 키)에서 직접 유도했으며,
strict load 파라미터 수가 104/136으로 정확히 떨어지는 것으로 검증.

구성 (인코더): conv3→128 → res128×2 → down → res→256, res → down → res→512, res
    → down → res512×3 → attn → res512 → GN·SiLU → conv512→8 → quant 8→8
디코더: post_quant 4→4 → conv4→512 → res512, attn, res512 → (res512×3 → up) ×2
    → res→256, res256×2 → up → res→128, res128×2 → GN·SiLU → conv128→3
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """GN → SiLU → conv → GN → SiLU → conv (+채널 변화 시 1×1 residual)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.groupnorm_1 = nn.GroupNorm(32, in_ch)
        self.conv_1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.groupnorm_2 = nn.GroupNorm(32, out_ch)
        self.conv_2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        if in_ch == out_ch:
            # in==out 블록은 state_dict에 residual_layer 키가 없다 → 파라미터 없는 항등 결로
            self.residual_layer = nn.Identity()
        else:
            self.residual_layer = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_1(F.silu(self.groupnorm_1(x)))
        h = self.conv_2(F.silu(self.groupnorm_2(h)))
        return h + self.residual_layer(x)


class DownsampleConv2d(nn.Conv2d):
    """stride-2 축소 conv — 비대칭 패딩 (0,1,0,1) 후 padding=0 통과 (SD 규약.
    대칭 padding=1과 공간 크기는 같지만 샘플링 그리드가 반 픽셀 어긋난다)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(F.pad(x, (0, 1, 0, 1)), self.weight, self.bias)


class VAEAttention(nn.Module):
    """mid-block 어텐션: GN → 채널=임베딩 단일 헤드 self-attention (잔차).
    in_proj/out_proj는 nn.Linear — 체크포인트 키(attention.in_proj.weight)와 일치하도록
    코어를 attention 서브모듈로 중첩. 1/√d 스케일링 (d_head=512)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.groupnorm = nn.GroupNorm(32, ch)
        self.attention = nn.Module()          # in_proj/out_proj 컨테이너 (키 중첩용)
        self.attention.in_proj = nn.Linear(ch, 3 * ch)
        self.attention.out_proj = nn.Linear(ch, ch)
        self.scale = 1.0 / (ch ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.groupnorm(x).reshape(B, C, H * W).permute(2, 0, 1)   # (HW, B, C)
        q, k, v = self.attention.in_proj(h).chunk(3, dim=-1)
        attn = torch.softmax(q.permute(1, 0, 2) @ k.permute(1, 2, 0) * self.scale, dim=-1)
        h = (attn @ v.permute(1, 0, 2)).permute(1, 0, 2)              # (B,L,L)@(B,L,C)→(B,L,C)→(L,B,C)
        h = self.attention.out_proj(h)
        return x + h.reshape(B, C, H, W)


def build_encoder() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 128, kernel_size=3, padding=1),          # 0
        ResidualBlock(128, 128),                               # 1
        ResidualBlock(128, 128),                               # 2
        DownsampleConv2d(128, 128, kernel_size=3, stride=2, padding=0),  # 3 down (비대칭 패딩)
        ResidualBlock(128, 256),                               # 4
        ResidualBlock(256, 256),                               # 5
        DownsampleConv2d(256, 256, kernel_size=3, stride=2, padding=0),  # 6 down
        ResidualBlock(256, 512),                               # 7
        ResidualBlock(512, 512),                               # 8
        DownsampleConv2d(512, 512, kernel_size=3, stride=2, padding=0),  # 9 down
        ResidualBlock(512, 512),                               # 10
        ResidualBlock(512, 512),                               # 11
        ResidualBlock(512, 512),                               # 12
        VAEAttention(512),                              # 13
        ResidualBlock(512, 512),                               # 14
        nn.GroupNorm(32, 512),                                 # 15
        nn.SiLU(),                                            # 16
        nn.Conv2d(512, 8, kernel_size=3, padding=1),           # 17 conv_out (mean+logvar)
        nn.Conv2d(8, 8, kernel_size=1),                         # 18 quant_conv
    )


def build_decoder() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(4, 4, kernel_size=1),                        # 0 post_quant_conv
        nn.Conv2d(4, 512, kernel_size=3, padding=1),            # 1 conv_in
        ResidualBlock(512, 512),                               # 2
        VAEAttention(512),                              # 3
        ResidualBlock(512, 512),                               # 4
        ResidualBlock(512, 512),                                # 5
        ResidualBlock(512, 512),                                # 6
        ResidualBlock(512, 512),                                # 7
        nn.Upsample(scale_factor=2, mode='nearest'),           # 8
        nn.Conv2d(512, 512, kernel_size=3, padding=1),          # 9
        ResidualBlock(512, 512),                               # 10
        ResidualBlock(512, 512),                                # 11
        ResidualBlock(512, 512),                                # 12
        nn.Upsample(scale_factor=2, mode='nearest'),           # 13
        nn.Conv2d(512, 512, kernel_size=3, padding=1),          # 14
        ResidualBlock(512, 256),                               # 15
        ResidualBlock(256, 256),                                # 16
        ResidualBlock(256, 256),                                # 17
        nn.Upsample(scale_factor=2, mode='nearest'),           # 18
        nn.Conv2d(256, 256, kernel_size=3, padding=1),          # 19
        ResidualBlock(256, 128),                               # 20
        ResidualBlock(128, 128),                                # 21
        ResidualBlock(128, 128),                                # 22
        nn.GroupNorm(32, 128),                                 # 23
        nn.SiLU(),                                             # 24
        nn.Conv2d(128, 3, kernel_size=3, padding=1),           # 25 conv_out
    )


class VAE(nn.Module):
    """이미지 ↔ 잠재 변환 래퍼 — 잠재는 SD 스케일(×0.18215)이 적용된 상태로 입출력된다."""

    SCALE = 0.18215   # SD 잠재 스케일 팩터 — encode에서 곱하고 decode에서 나눈다 (튜토리얼 규약)

    def __init__(self, encoder_path: str, decoder_path: str) -> None:
        super().__init__()
        self.encoder = build_encoder()
        self.decoder = build_decoder()
        enc_sd = torch.load(encoder_path, map_location='cpu', weights_only=False)
        dec_sd = torch.load(decoder_path, map_location='cpu', weights_only=False)
        self.encoder.load_state_dict(enc_sd, strict=True)
        self.decoder.load_state_dict(dec_sd, strict=True)

    @torch.no_grad()
    def encode(self, x: torch.Tensor, noise: bool = True) -> torch.Tensor:
        """x (B,3,H,W) ∈ [-1,1] → 잠재 (B,4,H/8,W/8), SD 스케일(×0.18215) 적용 — std≈1."""
        h = self.encoder(x)                                    # (B, 8, h, w)
        mean, logvar = h[:, :4], h[:, 4:]                      # 앞 절반 mean (규약 확인됨)
        logvar = logvar.clamp(-30, 20)
        z = mean + (0.5 * logvar).exp() * (torch.randn_like(mean) if noise else 0)
        return z * self.SCALE

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z (B,4,h,w) [SD 스케일] → (B,3,8h,8w) ∈ [-1,1]."""
        return self.decoder(z / self.SCALE)
