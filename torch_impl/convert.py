"""Convert a PyTorch Recurloop checkpoint to hcrot npz weights.

PyTorch ``nn.Linear`` stores weight as ``(out, in)`` and bias as
``(out,)``; hcrot stores ``(in, out)`` and ``(1, out)``. Every other
parameter (embedding, norm weights, injection B/dt_bias/A_log,
router static/dynamic coefficients) has the same layout in both
implementations. LayerNorm biases stay one-dimensional; only
nn.Linear biases become ``(1, out)``.
"""

import json
import os
from typing import Dict

import numpy as np


def torch_state_to_hcrot(state_dict: Dict) -> Dict[str, np.ndarray]:
    """Map a torch state_dict to hcrot parameter names/shapes."""
    converted: Dict[str, np.ndarray] = {}
    for name, value in state_dict.items():
        array = value.detach().cpu().numpy() \
            if hasattr(value, 'detach') else np.asarray(value)
        array = np.asarray(array, dtype=np.float32)
        if name.endswith('.weight') and array.ndim == 2 \
                and 'token_embedding' not in name:
            # nn.Linear (out, in) -> hcrot Linear (in, out).
            array = array.T.copy()
        elif name.endswith('.bias') and array.ndim == 1 \
                and 'layer_norm' not in name:
            # nn.Linear bias (out,) -> hcrot bias (1, out).
            array = array[None, :].copy()
        converted[name] = array
    return converted


def save_hcrot_npz(state_dict: Dict, config: dict, path: str) -> str:
    """Save converted weights plus a JSON config sidecar entry."""
    converted = torch_state_to_hcrot(state_dict)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = dict(converted)
    payload['__config_json__'] = np.array(json.dumps(config))
    np.savez(path, **payload)
    return path


def load_hcrot_npz(path: str):
    """Return (state_dict, config dict) from a converted npz file."""
    with np.load(path, allow_pickle=False) as data:
        config = json.loads(str(data['__config_json__']))
        state = {name: data[name] for name in data.files
                 if name != '__config_json__'}
    return state, config


def hcrot_state_to_torch(state_dict: Dict[str, np.ndarray]) -> Dict:
    """Inverse of torch_state_to_hcrot (for tests and warm starts)."""
    import torch

    converted = {}
    for name, array in state_dict.items():
        array = np.asarray(array, dtype=np.float32)
        if name.endswith('.weight') and array.ndim == 2 \
                and 'token_embedding' not in name:
            array = array.T.copy()
        elif name.endswith('.bias') and array.ndim == 2:
            array = array[0].copy()
        converted[name] = torch.from_numpy(array)
    return converted
