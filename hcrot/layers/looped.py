from typing import *

from hcrot._backend import np, to_device
from numpy.typing import NDArray

from .layer import Linear
from .module import Module, ModuleList
from .gpt import GPTBlock


def _resolve(module: Module, path: str) -> Tuple[Module, str]:
    """'ff.fc.weight' 같은 상대 경로를 순회해 (부모 모듈, 리프 이름)을 반환한다.
    getattr은 Module.__getattr__을 거쳐 _modules/_parameters를 조회한다."""
    parts = path.split('.')
    for p in parts[:-1]:
        module = getattr(module, p)
    return module, parts[-1]


def _is_param_name(leaf: str) -> bool:
    """실제 학습 파라미터(weight/bias 계열)만 골라낸다. hcrot은 순전파 캐시(x, X 등)도
    _parameters에 Parameter로 등록될 수 있어, 파라미터 주입·저장 시 화이트리스트가 필요하다."""
    return leaf.endswith(('weight', 'bias'))


class LoopedCore(Module):
    """Looped Transformer 코어 — prelude → 재귀 블록 ×N → coda.

    prelude 출력 z를 매 반복마다 재주입(input injection)한다:
        z  = prelude(x)
        h  = z
        i번째 반복: h = loop_i( adapt(concat(h, z)) )    # inject=False면 h = loop_i(h)
        out = coda(h)

    파라미터 절감을 위해 재귀 블록 N개 사본은 0번 사본의 Parameter 객체를 공유한다(tying).
    hcrot의 역전파 캐시는 모듈 인스턴스별로 유지되므로, 같은 *객체*를 N번 호출하는 방식과
    달리 각 사본의 backward가 정확하다. 주입 지점의 그래디언트 분기(fan-in)와 공유
    파라미터의 dw 합산은 이 backward가 직접 계산한다(diffusion 주입과 같은 방식).

    주의:
    - 옵티마이저는 LoopedCore 분기에서 in-place로 갱신해야 tying이 유지된다(setattr 교체 금지).
    - num_loops는 추론 중 사본 수보다 크게 설정해 사본을 순환 재사용할 수 있다(test-time depth scaling).
      학습(backward) 중에는 num_loops <= 사본 수여야 한다 — 그 범위에서는 임의의 N으로 학습 가능
      (랜덤 N 샘플링. backward는 forward에서 실행된 _N_used개 사본만 순회한다).
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 prelude_layers: int = 2, loop_layers: int = 4, coda_layers: int = 2,
                 num_loops: int = 2, inject: bool = True) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_loops = num_loops      # 추론 중 바꿔 논리적 깊이를 조절할 수 있다
        self.inject = inject            # 주입(input injection) on/off

        self.prelude = ModuleList([GPTBlock(embed_dim, num_heads) for _ in range(prelude_layers)])
        self.coda = ModuleList([GPTBlock(embed_dim, num_heads) for _ in range(coda_layers)])
        self.loop = ModuleList([
            ModuleList([GPTBlock(embed_dim, num_heads) for _ in range(loop_layers)])
            for _ in range(num_loops)
        ])
        # 주입 어댑터: concat(h, z) → embed_dim. 반복마다 호출되므로 하나의 Linear을 재사용하면
        # 순전파 캐시(X)가 마지막 호출로 덮어써진다 — 사본을 두고 파라미터는 공유한다(재귀 블록과 같은 방식)
        self.adapts = ModuleList([Linear(2 * embed_dim, embed_dim) for _ in range(num_loops)])

        self.tie()

    def extra_repr(self) -> str:
        return (f'embed_dim={self.embed_dim}, loops={self.num_loops}'
                f'({len(self.loop)}x{len(self.loop[0])} blocks), inject={self.inject}')

    def tie(self) -> None:
        """재귀 블록 사본(1..N-1)이 0번 사본의 Parameter 객체를 공유하도록 주입한다.
        dtype 변환(fp32 등)으로 Parameter 객체가 교체된 뒤에 다시 호출하면 재결합된다."""
        for i in range(1, len(self.loop)):
            for j in range(len(self.loop[i])):
                dst = self.loop[i][j]
                for name, param in self.loop[0][j].named_parameters():
                    parent, leaf = _resolve(dst, name)
                    if not _is_param_name(leaf):
                        continue   # 순전파 캐시는 건너뛴다
                    parent.__setattr__(leaf, param)
        for i in range(1, len(self.adapts)):
            for name, param in self.adapts[0].named_parameters():
                parent, leaf = _resolve(self.adapts[i], name)
                if not _is_param_name(leaf):
                    continue
                parent.__setattr__(leaf, param)

    def named_parameters(self, prefix: str = '', recursive: bool = True):
        """공유된 재귀 블록 파라미터는 0번 사본 경로로 한 번만 열거한다(state_dict 중복 방지)."""
        seen = set()
        for name, param in super().named_parameters(prefix, recursive):
            key = id(param)
            if key in seen:
                continue
            seen.add(key)
            yield name, param

    def load_state_dict(self, state_dict: Dict[str, NDArray]) -> None:
        """in-place 로드 — Parameter 객체를 교체하지 않아 재귀 블록 공유가 유지된다."""
        named_params = dict(self.named_parameters())
        for name, value in state_dict.items():
            if name not in named_params:
                raise KeyError(f'Missing key in state_dict: {name}')
            param = named_params[name]
            if param.shape != value.shape:
                raise RuntimeError(f'Size mismatch : expected {param.shape} but found {value.shape}')
            param[...] = to_device(value)

    def forward(self, x: NDArray) -> NDArray:
        self._N_used = self.num_loops
        self._used_inject = bool(self.inject)   # backward는 forward 시점의 플래그를 따른다

        z = x
        for blk in self.prelude:
            z = blk(z)

        h = z
        for i in range(self._N_used):
            if self._used_inject:
                h = self.adapts[i % len(self.adapts)](np.concatenate([h, z], axis=-1))
            for blk in self.loop[i % len(self.loop)]:
                h = blk(h)

        for blk in self.coda:
            h = blk(h)
        return h

    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        if self._N_used > len(self.loop):
            raise RuntimeError(
                f'num_loops({self._N_used})가 사본 수({len(self.loop)})보다 크면 backward할 수 없다 '
                '— 순환 재사용(num_loops > 사본 수)은 추론에서만 사용한다')

        # 공유 검증 — untied면 dw 병합이 다른 파라미터를 같은 키로 합쳐버린다
        for i in range(1, len(self.loop)):
            for j in range(len(self.loop[i])):
                if id(self.loop[0][j].ln1.weight) != id(self.loop[i][j].ln1.weight):
                    raise RuntimeError(f'loop.{i}.{j} 파라미터 공유가 끊어졌다 — tie()를 다시 호출한다')
        for i in range(1, len(self.adapts)):
            if id(self.adapts[0].weight) != id(self.adapts[i].weight):
                raise RuntimeError(f'adapts.{i} 파라미터 공유가 끊어졌다 — tie()를 다시 호출한다')

        d = self.embed_dim
        grad_sum: Dict[int, NDArray] = {}   # id(param) → 그래디언트 합 (공유 파라미터는 사용처마다 누적)
        canon: Dict[int, str] = {}          # id(param) → 정규 경로(0번 사본 기준)

        def merge(module: Module, dw: Dict[str, NDArray], db: Dict[str, NDArray],
                  prefix: str, canonical: Optional[str] = None) -> None:
            cp = canonical if canonical is not None else prefix
            for k, g in {**dw, **db}.items():
                parent, leaf = _resolve(module, k)
                p = getattr(parent, leaf)
                key = id(p)
                if key in grad_sum:
                    grad_sum[key] = grad_sum[key] + g
                else:
                    grad_sum[key] = g
                    canon[key] = cp + k

        # 1) coda 역방향
        for j in reversed(range(len(self.coda))):
            dz, dw, db = self.coda[j].backward(dz)
            merge(self.coda[j], dw, db, f'coda.{j}.')

        # 2) 재귀 블록 역방향 — 주입 지점의 dz(z)를 누산해 prelude로 전달한다
        # 순회는 forward에서 실행된 반복(_N_used)만: 랜덤 N 학습에서 n < 사본 수일 때
        # 미실행 사본(i >= n)의 캐시는 유효하지 않으므로 건너뛴다.
        dz_z = None
        for i in reversed(range(self._N_used)):
            stack = self.loop[i]
            for j in reversed(range(len(stack))):
                dz, dw, db = stack[j].backward(dz)
                merge(stack[j], dw, db, f'loop.{i}.{j}.', f'loop.0.{j}.')  # 공유 → 0번 사본 경로로 병합

            # dz는 이제 i번째 사본의 입력 a_i에 대한 그래디언트
            if self._used_inject:
                # Linear.backward는 (dx, dw 배열, db 배열)을 반환 — GPTBlock과 달리 dict가 아니다.
                # 사본별 캐시로 backward하고, 기울기는 공유(0번) 파라미터 id로 합산한다
                dx, dw_a, db_a = self.adapts[i].backward(dz)
                for leaf, g in (('weight', dw_a), ('bias', db_a)):
                    key = id(getattr(self.adapts[0], leaf))
                    if key in grad_sum:
                        grad_sum[key] = grad_sum[key] + g
                    else:
                        grad_sum[key] = g
                        canon[key] = f'adapts.0.{leaf}'
                dx_h, dx_z = dx[..., :d], dx[..., d:]
                dz_z = dx_z if dz_z is None else dz_z + dx_z
                if i == 0:
                    dz_z = dz_z + dx_h   # h_0 = z — 어댑터의 앞 절반도 prelude 출력으로 흐른다
                else:
                    dz = dx_h
            elif i == 0:
                dz_z = dz               # h_0 = z

        # 3) prelude 역방향 (누산된 주입 그래디언트를 합쳐 전달)
        dz = dz_z
        for j in reversed(range(len(self.prelude))):
            dz, dw, db = self.prelude[j].backward(dz)
            merge(self.prelude[j], dw, db, f'prelude.{j}.')

        # 4) 병합 결과를 정규 경로로 반환 — 공유 파라미터는 키 하나
        dw_out, db_out = {}, {}
        for key, path in canon.items():
            leaf = path.split('.')[-1]
            if leaf == 'bias' or leaf.endswith('_bias'):
                db_out[path] = grad_sum[key]
            else:
                dw_out[path] = grad_sum[key]
        return dz, dw_out, db_out