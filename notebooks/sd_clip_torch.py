"""CLIP ViT-L/14 텍스트 인코더 — torch 포팅 (hcrot 잠재 확산 조건화용).

가중치: jinseokim/stable-diffusion-pytorch-data의 clip.pt (kjsman 튜토리얼 포맷,
state_dict 148키: embedding 2 + 12레이어×12 + 최종 layernorm 2).
이 체크포인트는 768→512 text projection을 포함하지 않는다 — 튜토리얼 UNet이
77토큰 컨텍스트(768d) 전체를 쓰기 때문. 여기서는 EOT 토큰의 최종-LN 벡터(768d)를
풀링해 단일 조건 벡터로 쓴다 (CLIP pooled 임베딩의 projection 전 단계).

토크나이저: GPT-2식 byte-level BPE (clip_vocab.json + clip_merges.txt),
`tokenizers` 라이브러리 사용 — transformers 의존 없음 (버전 충돌 회피).
"""
import json
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

SOT, EOT, N_CTX = 49406, 49407, 77   # <|startoftext|>, <|endoftext|>, 최대 길이


class CLIPEmbedding(nn.Module):
    def __init__(self, n_vocab: int = 49408, n_embd: int = 768, n_token: int = 77) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_embd)
        self.position_value = nn.Parameter(torch.zeros((n_token, n_embd)))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(tokens) + self.position_value


class CLIPLayer(nn.Module):
    """LN → causal self-attention (12헤드, 1/√64 스케일) → 잔차 →
    LN → MLP(768→3072→768, QuickGELU) → 잔차."""

    def __init__(self, n_head: int = 12, n_embd: int = 768) -> None:
        super().__init__()
        self.layernorm_1 = nn.LayerNorm(n_embd)
        self.attention = nn.Module()                 # in_proj/out_proj 컨테이너 (키 중첩)
        self.attention.in_proj = nn.Linear(n_embd, 3 * n_embd)
        self.attention.out_proj = nn.Linear(n_embd, n_embd)
        self.layernorm_2 = nn.LayerNorm(n_embd)
        self.linear_1 = nn.Linear(n_embd, 4 * n_embd)
        self.linear_2 = nn.Linear(4 * n_embd, n_embd)
        self.n_head = n_head
        self.d_head = n_embd // n_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        residue = x
        h = self.layernorm_1(x)
        q, k, v = self.attention.in_proj(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / (self.d_head ** 0.5)   # (B, H, L, L)
        mask = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(mask, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        h = (attn @ v).transpose(1, 2).reshape(B, L, C)
        x = residue + self.attention.out_proj(h)

        residue = x
        h = self.layernorm_2(x)
        h = self.linear_1(h)
        h = h * torch.sigmoid(1.702 * h)             # QuickGELU
        x = residue + self.linear_2(h)
        return x


class CLIPText(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = CLIPEmbedding()
        self.layers = nn.ModuleList([CLIPLayer() for _ in range(12)])
        self.layernorm = nn.LayerNorm(768)

    def forward(self, tokens: torch.LongTensor) -> torch.Tensor:
        """tokens (B,77) → 최종-LN 상태 (B,77,768)."""
        h = self.embedding(tokens.type(torch.long))
        for layer in self.layers:
            h = layer(h)
        return self.layernorm(h)


class ClipTokenizer:
    """튜토리얼 규약 BPE — 공백은 청크에서 제외(단어 사이 토큰 없음),
    청크 마지막 글자에 '</w>' 마커, 바이트→유니코드 매핑(제어/공백 바이트는 chr(256+k)).
    표준 CLIP(GPT-2 byte-level Ġ)이 아니다 — 이 vocab/merges는 튜토리얼 재색인 포맷."""

    def __init__(self, vocab_path: str, merges_path: str) -> None:
        import unicodedata
        with open(vocab_path, encoding='utf-8') as f:
            self.vocab = json.load(f)
        with open(merges_path, encoding='utf-8') as f:
            lines = f.read().split('\n')[1:-1]        # version 행·끝 빈 행 제외
        self.merges = {tuple(l.split()): i for i, l in enumerate(lines)}
        self.bos, self.eos, self.pad = SOT, EOT, EOT
        self.max_length = 77
        table, special = {}, 0
        for byte in range(256):
            cat = unicodedata.category(chr(byte))
            if cat[0] not in ('C', 'Z'):
                table[byte] = chr(byte)
            else:
                table[byte] = chr(special + 256); special += 1
        self.bytes_table = table
        try:
            import regex as _re
            self._pat = _re.compile(
                r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
                _re.IGNORECASE)
        except ImportError:
            import re as _re
            self._pat = _re.compile(r"""[a-zA-Z]+|[0-9]|[^\sa-zA-Z0-9]+""")

    def _bpe(self, chunk: str) -> list:
        from functools import lru_cache
        words = list(chunk)
        words[-1] += '</w>'
        while len(words) > 1:
            pairs = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
            valid = [p for p in pairs if p in self.merges]
            if not valid:
                break
            first, second = min(valid, key=lambda p: self.merges[p])
            new_words = []
            for w in words:
                if w == second and new_words and new_words[-1] == first:
                    new_words[-1] = first + second
                else:
                    new_words.append(w)
            words = new_words
        return words

    def encode(self, text: str) -> list:
        import re, unicodedata
        text = unicodedata.normalize('NFC', text)
        text = re.sub(r'\s+', ' ', text).strip().lower()
        tokens = [self.bos]
        for chunk in self._pat.findall(text):
            chunk = ''.join(self.bytes_table[b] for b in chunk.encode('utf-8'))
            tokens.extend(self.vocab[w] for w in self._bpe(chunk))
        tokens.append(self.eos)
        tokens = tokens[:self.max_length]
        return tokens + [self.pad] * (self.max_length - len(tokens))

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        return [self.encode(t) for t in texts]


class ClipTextEmbedder:
    """텍스트 → 단위 노름 EOT 임베딩 (B,768). 빈 프롬프트는 [SOT,EOT,패딩] → 무조건부."""

    def __init__(self, ckpt_path: str, vocab_path: str, merges_path: str, device: str = 'cuda') -> None:
        self.model = CLIPText()
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(device).eval()
        self.tokenizer = ClipTokenizer(vocab_path, merges_path)
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: List[str]) -> torch.Tensor:
        """텍스트 목록 → 단위 노름 EOT 임베딩 (B,768). 첫 EOT 위치(=argmax 토큰 id)에서 풀링 — HF CLIP과 동일 규약."""
        ids = self.tokenizer.encode_batch(texts)
        tokens = torch.tensor(ids, dtype=torch.long, device=self.device)
        state = self.model(tokens)                              # (B, 77, 768)
        eot_idx = tokens.argmax(dim=-1)                         # 시퀀스 내 최대 id = 첫 EOT
        eot = state[torch.arange(len(texts), device=self.device), eot_idx]
        return eot / eot.norm(dim=-1, keepdim=True)
