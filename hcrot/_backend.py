"""hcrot array backend.

HCROT_BACKEND 환경 변수로 학습 경로의 배열 라이브러리를 선택한다 (기본: numpy).
- HCROT_BACKEND=cupy → cupy (GPU 가속)
- 그 외 → numpy (기존 동작과 완전히 동일)

hcrot 내부 모듈들은 `from hcrot._backend import np` 로 백엔드를 사용하며,
환경 변수는 hcrot 패키지를 처음 import 하기 전에 지정해야 한다.
"""
import os

BACKEND = os.environ.get("HCROT_BACKEND", "numpy").strip().lower()

if BACKEND == "cupy":
    import cupy as np
    is_cupy = True
else:
    import numpy as np
    is_cupy = False


def to_host(x):
    """배열을 호스트(numpy) 사본으로 변환 — state_dict 저장·시각화용."""
    if is_cupy:
        return np.asnumpy(x)
    return np.array(x, copy=True)


def to_device(x):
    """배열을 백엔드 디바이스로 변환 — load_state_dict용 (numpy 백엔드이면 그대로)."""
    if is_cupy:
        return np.asarray(x)
    return x
