from numpy.typing import NDArray
from typing import Tuple, Mapping
from hcrot.utils import *
from hcrot.layers import *
from hcrot.backend import asarray, use_backend, eval as backend_eval

def build_param_map(module, prefix=""):
    param_map = {}
    for name, submodule in module._modules.items():
        full_name = f"{prefix}.{name}" if prefix else name
        param_map[id(submodule)] = full_name
        param_map.update(build_param_map(submodule, full_name))
    return param_map

class Optimizer:
    """Gradient Descent"""
    def __init__(self, model: Module, lr_rate: float) -> None:
        self.model = model
        self.lr_rate = lr_rate

    def update(self, dz: NDArray) -> None:
        # Gradients are computed on (and parameters live on) the model's
        # compute backend; ``dz`` may be a NumPy array coming from user code.
        with use_backend(self.model.backend):
            self._update(dz)

    def apply_grads(self, dw, db) -> None:
        """Apply precomputed parameter gradients (e.g. after clipping).

        For dict-gradient models such as Huginn, where the caller runs
        ``model.backward`` itself instead of ``update(dz)``.
        """
        if hasattr(self, 't'):
            self.t += 1
        with use_backend(self.model.backend):
            for state_name in ("m", "v"):
                state = getattr(self, state_name, None)
                if isinstance(state, dict):
                    setattr(self, state_name,
                            {key: asarray(value) for key, value in state.items()})
            self._apply_dict_grads(self.model, '', dw, db)
            self._eval_parameters()

    def _update(self, dz: NDArray) -> None:
        # Optimizer state may have been initialized before backend selection.
        for state_name in ("m", "v"):
            state = getattr(self, state_name, None)
            if isinstance(state, dict):
                setattr(self, state_name, {key: asarray(value) for key, value in state.items()})
        dz = asarray(dz)

        # A model that is itself a single dict-gradient module (e.g. a
        # bare Huginn) has no wrapper for the graph walk below to find.
        if isinstance(self.model, (Huginn, Recurloop)):
            dw, db = self.model.backward(dz)
            self._apply_dict_grads(self.model, '', dw, db)
            self._eval_parameters()
            return
        if isinstance(self.model, (GPTBlock, SwiGLU, CausalSelfAttention, SandwichBlock)):
            _, dw, db = self.model.backward(dz)
            self._apply_dict_grads(self.model, '', dw, db)
            self._eval_parameters()
            return

        param_map = build_param_map(self.model)

        for id_, module in reversed(self.model.computational_graph):
            name = param_map[id_]
            
            if isinstance(module, (Linear, Conv2d, ConvTranspose2d)):
                dz, dw, db = module.backward(dz)
                module.weight = self.weight_update(f'{name}.weight', module.weight, dw, self.lr_rate)
                if module.bias is not None:
                    module.bias = self.weight_update(f'{name}.bias', module.bias, db, self.lr_rate)
            
            elif isinstance(module, (RNN, LSTM)):
                dz, dw, db = module.backward(dz)
                for k, v in {**dw, **db}.items():
                    new_weight = self.weight_update(f'{name}.{k}', getattr(module, k), v, self.lr_rate)
                    module.__setattr__(k, new_weight)
            
            elif isinstance(module, (Transformer, TransformerDecoder)):
                dz, _, dw, db = module.backward(dz)
                for k, v in {**dw, **db}.items():
                    i = k.rindex('.')
                    module_name, param = k[:i], k[i+1:]
                    new_weight = self.weight_update(f'{name}.{k}', getattr(module.get_submodule(module_name), param), v, self.lr_rate)
                    module.get_submodule(module_name).__setattr__(param, new_weight)
            
            elif isinstance(module, TransformerEncoder):
                dz, dw, db = module.backward(dz)
                for k, v in {**dw, **db}.items():
                    i = k.rindex('.')
                    module_name, param = k[:i], k[i+1:]
                    new_weight = self.weight_update(f'{name}.{k}', getattr(module.get_submodule(module_name), param), v, self.lr_rate)
                    module.get_submodule(module_name).__setattr__(param, new_weight)
            
            elif isinstance(module, UNetModel):
                dz, _, dw, db = module.backward(dz)
                for k, v in {**dw, **db}.items():
                    i = k.rindex('.')
                    module_name, param = k[:i], k[i+1:]
                    new_weight = self.weight_update(f'{name}.{k}', getattr(module.get_submodule(module_name), param), v, self.lr_rate)
                    module.get_submodule(module_name).__setattr__(param, new_weight)
            
            elif isinstance(module, Embedding):
                dz, dw = module.backward(dz)
                module.weight = self.weight_update(f'{name}.weight', module.weight, dw, self.lr_rate)
            
            elif isinstance(module, LayerNorm):
                if module.elementwise_affine:
                    if module.bias is not None:
                        dz, dw, db = module.backward(dz)
                        module.weight = self.weight_update(f'{name}.weight', module.weight, dw, self.lr_rate)
                        module.bias = self.weight_update(f'{name}.bias', module.bias, db, self.lr_rate)
                    else:
                        dz, dw, _ = module.backward(dz)
                        module.weight = self.weight_update(f'{name}.weight', module.weight, dw, self.lr_rate)
                else:
                    dz, _, _ = module.backward(dz)
            
            elif isinstance(module, RMSNorm):
                dz, dw, _ = module.backward(dz)
                module.weight = self.weight_update(f'{name}.weight', module.weight, dw, self.lr_rate)

            elif isinstance(module, GroupNorm):
                if module.affine:
                    dz, dw, db = module.backward(dz)
                    module.weight = self.weight_update(f'{name}.weight', module.weight, dw, self.lr_rate)
                    module.bias = self.weight_update(f'{name}.bias', module.bias, db, self.lr_rate)
                else:
                    dz, _, _ = module.backward(dz)
            
            elif isinstance(module, (Huginn, Recurloop)):
                dw, db = module.backward(dz)
                self._apply_dict_grads(module, name, dw, db)

            elif isinstance(module, (GPTBlock, SwiGLU, CausalSelfAttention, SandwichBlock)):
                dz, dw, db = module.backward(dz)
                self._apply_dict_grads(module, name, dw, db)
            
            elif isinstance(module, GPTEmbedding):
                dw = module.backward(dz)
                for k, v in dw.items():
                    i = k.rindex('.')
                    module_name, param = k[:i], k[i+1:]
                    new_weight = self.weight_update(f'{name}.{k}', getattr(module.get_submodule(module_name), param), v, self.lr_rate)
                    module.get_submodule(module_name).__setattr__(param, new_weight)

            else:
                dz = module.backward(dz)

        self._eval_parameters()

    def _apply_dict_grads(self, module, name, dw, db) -> None:
        for k, v in {**dw, **db}.items():
            if '.' in k:
                i = k.rindex('.')
                module_name, param = k[:i], k[i+1:]
                submodule = module.get_submodule(module_name)
            else:
                # Root-level parameter (e.g. Recurloop decay_raw).
                param = k
                submodule = module
            key = f'{name}.{k}' if name else k
            new_weight = self.weight_update(key, getattr(submodule, param), v, self.lr_rate)
            submodule.__setattr__(param, new_weight)

    def _eval_parameters(self) -> None:
        # MLX is lazy; materialize updated parameters and optimizer moments
        # once per training step rather than letting graphs grow across epochs.
        values = list(self.model.parameters())
        for state_name in ("m", "v"):
            state = getattr(self, state_name, None)
            if isinstance(state, dict):
                values.extend(state.values())
        backend_eval(*values)
    
    def weight_update(self, id: int, weight: NDArray, grad: NDArray, lr_rate: float) -> NDArray:
        updated_weight = weight - (lr_rate * grad)
        return Parameter(updated_weight)
    
    def _initialize(self) -> Mapping[str, NDArray]:
        # zeros_like dispatches on the parameter's own array type.
        weights = {key : np.zeros_like(param) for key, param in self.model.named_parameters()}
        return weights

class SGD(Optimizer):
    """Stochastic Gradient Descent"""
    def __init__(self, net: Module, lr_rate: float, momentum: float = 0.9) -> None:
        super().__init__(net, lr_rate)
        self.momentum = momentum
        self.v = self._initialize()
    
    def update(self, dz: NDArray) -> None:
        return super().update(dz)

    def weight_update(self, id: int, weight: NDArray, grad: NDArray, lr_rate: float) -> NDArray:
        self.v[id] = self.momentum * self.v[id] - lr_rate * grad
        updated_weight = weight + self.v[id]
        return Parameter(updated_weight)

class Adam(Optimizer):
    """Adaptive moment estimation"""
    def __init__(self, net: Module, lr_rate: float, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        super().__init__(net, lr_rate)
        self.betas = betas
        self.eps = eps
        self.m = self._initialize()
        self.v = self._initialize()
        self.memo = {
            betas[0]: {0:1, 1:betas[0]},
            betas[1]: {0:1, 1:betas[1]}
        }
        self.t = 0
    
    def update(self, dz: NDArray) -> None:
        self.t += 1
        return super().update(dz)

    def weight_update(self, id: int, weight: NDArray, grad: NDArray, lr_rate: float) -> NDArray:
        self.m[id] = self.betas[0] * self.m[id] + (1 - self.betas[0]) * grad
        self.v[id] = self.betas[1] * self.v[id] + (1 - self.betas[1]) * (grad ** 2)
        m_hat = self.m[id] / (1 - self._pow(self.betas[0], self.t))
        v_hat = self.v[id] / (1 - self._pow(self.betas[1], self.t))
        updated_weight = weight - lr_rate * m_hat / (np.sqrt(v_hat) + self.eps)
        return Parameter(updated_weight)

    def _pow(self, beta: float, t: int) -> float:
        if t in self.memo[beta].keys():
            return self.memo[beta][t]
        
        if t%2==0:
            r = self._pow(beta, t//2)
            self.memo[beta][t] = r * r
            return self.memo[beta][t]
        
        r = self._pow(beta, t//2)
        self.memo[beta][t] = r * r * beta
        return self.memo[beta][t]

class AdamW(Optimizer):
    """Adaptive moment estimation with Weight Decay"""
    def __init__(self, net: Module, lr_rate: float, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01) -> None:
        super().__init__(net, lr_rate)
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = self._initialize()
        self.v = self._initialize()
        self.memo = {
            betas[0]: {0:1, 1:betas[0]},
            betas[1]: {0:1, 1:betas[1]}
        }
        self.t = 0
    
    def update(self, dz: NDArray) -> None:
        self.t += 1
        return super().update(dz)
    
    def weight_update(self, id: int, weight: NDArray, grad: NDArray, lr_rate: float) -> NDArray:
        weight = weight * (1 - lr_rate * self.weight_decay)
        self.m[id] = self.betas[0] * self.m[id] + (1 - self.betas[0]) * grad
        self.v[id] = self.betas[1] * self.v[id] + (1 - self.betas[1]) * (grad ** 2)
        m_hat = self.m[id] / (1 - self._pow(self.betas[0], self.t))
        v_hat = self.v[id] / (1 - self._pow(self.betas[1], self.t))
        updated_weight = weight - lr_rate * m_hat / (np.sqrt(v_hat) + self.eps)
        return Parameter(updated_weight)

    def _pow(self, beta: float, t: int) -> float:
        if t in self.memo[beta].keys():
            return self.memo[beta][t]
        
        if t%2==0:
            r = self._pow(beta, t//2)
            self.memo[beta][t] = r * r
            return self.memo[beta][t]
        
        r = self._pow(beta, t//2)
        self.memo[beta][t] = r * r * beta
        return self.memo[beta][t]