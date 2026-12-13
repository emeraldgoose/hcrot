import weakref
from itertools import chain
from collections import OrderedDict
from typing import *
from typing_extensions import *

from hcrot.backend import (
    np, asarray, to_numpy, get_backend, use_backend, array_kind, convert_tree,
)
from numpy.typing import NDArray

T = TypeVar("T", bound="Module")

def _forward_unimplemented(self, *input: Any) -> None:
    raise NotImplementedError(
        f'Module [{type(self).__name__}] is missing the required "forward" function'
    )

# id(array) -> weakref to the array (or the array itself when it cannot be
# weakly referenced).  Holding strong references here made every temporary
# ``Parameter(...)`` (e.g. an updated copy that is only copied into an existing
# parameter in place) live forever -- a per-step memory leak.
_PARAMETER_OBJECTS = {}


def _register_parameter(value):
    key = id(value)
    try:
        def _drop(ref, key=key):
            if _PARAMETER_OBJECTS.get(key) is ref:
                _PARAMETER_OBJECTS.pop(key, None)
        _PARAMETER_OBJECTS[key] = weakref.ref(value, _drop)
    except TypeError:               # array type without weakref support
        _PARAMETER_OBJECTS[key] = value


def _tracked_parameter(key):
    tracked = _PARAMETER_OBJECTS.get(key)
    if isinstance(tracked, weakref.ref):
        return tracked()
    return tracked


class _ParameterMeta(type):
    def __instancecheck__(cls, instance):
        # Parameters are backend-native arrays, not ndarray subclasses. Track
        # factory-created tensors so ordinary activation/cache arrays are not
        # accidentally registered as trainable parameters.
        tracked = _tracked_parameter(id(instance))
        return tracked is not None and tracked is instance


class Parameter(metaclass=_ParameterMeta):
    """Factory for trainable backend-native arrays.

    ``Parameter(data)`` remains the public construction API, but returns a
    NumPy ndarray or MLX array (according to the active compute backend)
    rather than wrapping either in a custom type.
    """
    def __new__(cls, data):
        value = asarray(data)
        _register_parameter(value)
        return value

def _to_backend(value):
    """Convert arrays (possibly nested) to the active compute backend."""
    if isinstance(value, (list, tuple)):
        converted = [_to_backend(item) for item in value]
        return type(value)(converted)
    if isinstance(value, dict):
        return {key: _to_backend(item) for key, item in value.items()}
    if hasattr(value, "shape") and not isinstance(value, Module):
        return asarray(value)
    return value


class Module:
    # Fallbacks; a root module gets its own ``computational_graph`` list on
    # every top-level call so several models can be trained side by side.
    computational_graph: List["Module"] = []
    _forward_depth: int = 0
    _active_graph: Optional[list] = None

    def __init__(self) -> None:
        self._modules: Dict[str, Module] = {}
        self._parameters: Dict[str, Parameter] = {}
        self._backend: Optional[str] = None  # None -> follow the default backend
        self.training = True

    def __setattr__(self, name: str, value: Any) -> None:
        # Replacing an existing parameter with a raw array is treated as a
        # parameter update (some legacy layers do this during initialization).
        old_value = self.__dict__.get(name)
        if old_value is not None and isinstance(old_value, Parameter):
            if not isinstance(value, Parameter) and hasattr(value, "shape"):
                value = Parameter(value)
            _PARAMETER_OBJECTS.pop(id(old_value), None)
            self._parameters.pop(name, None)

        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, Parameter):
            self._parameters[name] = value
        super().__setattr__(name, value)

    def __getattr__(self, name: str) -> Union[Parameter, "Module"]:
        if "_parameters" in self.__dict__:
            _parameters = self.__dict__["_parameters"]
            if name in _parameters:
                return _parameters[name]
        if "_modules" in self.__dict__:
            modules = self.__dict__["_modules"]
            if name in modules:
                return modules[name]
        raise AttributeError(f"{type(self).__name__} has no attribute '{name}'")

    def get_submodule(self, target: str) -> T:
        target = target.split('.')

        if isinstance(self, (Sequential, ModuleList)):
            module: T = self[int(target[0])]
            target = target[1:]
            if len(target) > 0:
                return module.get_submodule('.'.join(target))
            return module
        
        module = self.__getattribute__(target[0])
        
        if len(target) > 1:
            return module.get_submodule('.'.join(target[1:]))
        
        return module

    def parameters(self) -> Iterator[Parameter]:
        return (param for _, param in self.named_parameters())

    def named_parameters(self, prefix: str = '', recursive: bool = True) -> Iterator[Tuple[str, Parameter]]:
        for name, param in self._parameters.items():
            yield prefix + name, param
        
        if recursive:
            for name, module in self._modules.items():
                submodule_prefix = prefix + name + '.'
                yield from module.named_parameters(submodule_prefix, recursive=True)

    forward: Callable[..., Any] = _forward_unimplemented

    @property
    def backend(self) -> str:
        """Compute backend this module runs on."""
        return self._backend or get_backend()

    def _sync_parameters_to_backend(self) -> None:
        """Move registered parameters recursively to the active compute backend."""
        for name, value in list(self._parameters.items()):
            converted = asarray(value)
            if converted is not value:
                _PARAMETER_OBJECTS.pop(id(value), None)
                converted = Parameter(converted)
                self._parameters[name] = converted
                super().__setattr__(name, converted)
        for child in self._modules.values():
            child._sync_parameters_to_backend()

    def _set_backend(self, name: Optional[str]) -> None:
        self._backend = name
        for child in self._modules.values():
            child._set_backend(name)

    def to_backend(self, name: Optional[str] = None):
        """Pin this module (and its children) to compute backend ``name``.

        Unlike ``hcrot.backend.set_backend`` this does not touch the global
        default, so modules on different backends can coexist.
        """
        name = name or get_backend()
        with use_backend(name):  # validates the name
            self._set_backend(name)
            self._sync_parameters_to_backend()
        return self

    def _call_nested(self, args, kwargs):
        args = tuple(_to_backend(value) for value in args)
        kwargs = {key: _to_backend(value) for key, value in kwargs.items()}

        Module._forward_depth += 1
        if Module._forward_depth == 2 and Module._active_graph is not None:
            Module._active_graph.append((id(self), self))
        try:
            return self.forward(*args, **kwargs)
        finally:
            Module._forward_depth -= 1

    def __call__(self, *args, **kwargs):
        if Module._forward_depth > 0:
            return self._call_nested(args, kwargs)

        # Top-level call: the module boundary.  Inputs are converted to the
        # module's compute backend and the output is converted back to the
        # kind of array the caller passed in (NumPy in -> NumPy out).
        backend = self.backend
        kind = array_kind(args, kwargs)
        with use_backend(backend):
            self._sync_parameters_to_backend()
            graph: list = []
            self.computational_graph = graph
            Module._active_graph = graph
            try:
                out = self._call_nested(args, kwargs)
            finally:
                Module._active_graph = None

        if kind is not None and kind != backend:
            out = convert_tree(out, kind)
        return out

    def train(self):
        self.training = True
        for _, module in self._modules.items():
            module.train()

    def eval(self):
        self.training = False
        for _, module in self._modules.items():
            module.eval()

    def state_dict(self) -> Dict[str, NDArray]:
        return {name: (to_numpy(param)).copy() for name, param in self.named_parameters()}

    def load_state_dict(self, state_dict: Dict[str, NDArray]) -> None:
        named_params = dict(self.named_parameters())

        with use_backend(self.backend):
            for name, value in state_dict.items():
                if name not in named_params:
                    raise KeyError(f'Missing key in state_dict: {name}')
                
                target_param = named_params[name]
                if tuple(target_param.shape) != tuple(value.shape):
                    raise RuntimeError(f'Size mismatch : expected {target_param.shape} but found {value.shape}')
                
                if '.' in name:
                    module_name, param_name = name.rsplit('.', 1)
                    module = self.get_submodule(module_name)
                else:
                    module, param_name = self, name
                module.__setattr__(param_name, Parameter(value))

    def add_module(self, name: str, module: T) -> None:
        self._modules[name] = module

    def _get_name(self) -> str:
        return self.__class__.__name__

    def extra_repr(self) -> str:
        return ''

    def __repr__(self) -> str:
        # torch.nn.Module
        extra_lines = []
        extra_repr = self.extra_repr()
        if extra_repr:
            extra_lines = extra_repr.split('\n')
        child_lines = []
        for key, module in self._modules.items():
            mod_str = repr(module).split('\n')
            name, mod_str = mod_str[0], mod_str[1:]
            mod_str = ''.join(list(map(lambda x: '\n  '+x, mod_str)))
            child_lines.append('(' + key + '): ' + name + mod_str)
        lines = extra_lines + child_lines
        main_str = self._get_name() + '('
        if lines:
            if len(extra_lines) == 1:
                main_str += extra_lines[0]
            else:
                main_str += '\n  ' + '\n  '.join(lines) + '\n'
        main_str += ')'
        return main_str

    __str__ = __repr__

class Sequential(Module):
    def __init__(self, *args) -> None:
        super().__init__()
        self.args = args
        for i, module in enumerate(args):
            self.add_module(str(i), module)
    
    def __getitem__(self, idx: Union[int, str]) -> T:
        return self.args[int(idx)]
    
    def forward(self, input):
        for module in self:
            input = module(input)
        return input
    
class ModuleList(Module):
    def __init__(self, modules: Optional[Iterable[Module]] = None) -> None:
        super().__init__()
        if modules is not None:
            self += modules

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += len(self)
        return self._modules[str(idx)]

    def __add__(self, other: Iterable[Module]):
        combined = ModuleList()
        for i, module in enumerate(chain(self, other)):
            combined.add_module(str(i), module)
        return combined
    
    def __iadd__(self, modules: Iterable[Module]):
        return self.extend(modules)
    
    def extend(self, modules: Iterable[Module]):
        offset = len(self)
        for i, module in enumerate(modules):
            self.add_module(str(offset + i), module)
        return self
    
    def __repr__(self) -> str:
        # torch.nn.ModuleList
        list_of_reprs = [repr(item) for item in self]
        if not len(list_of_reprs):
            return self._get_name() + '()'
        
        start_end_indices = [[0, 0]]
        repeated_blocks = [list_of_reprs[0]]
        for i, r in enumerate(list_of_reprs[1:], 1):
            if r == repeated_blocks[-1]:
                start_end_indices[-1][1] += 1
                continue

            start_end_indices.append([i, i])
            repeated_blocks.append(r)
        
        lines = []
        main_str = self._get_name() + '('
        for (start_id, end_id), block_repr in zip(start_end_indices, repeated_blocks):
            local_repr = f"({start_id}): {block_repr}"

            if start_id != end_id:
                n = end_id - start_id + 1
                local_repr = f"({start_id}-{end_id}): {n} x {block_repr}"

            local_repr = '\n'.join([('  ') + line if i>0 else line for i, line in  enumerate(local_repr.split('\n'))])
            lines.append(local_repr)

        main_str += '\n  ' + '\n  '.join(lines) + '\n'
        main_str += ')'
        return main_str

class ModuleDict(Module):
    _modules: dict[str, Module]

    def __init__(self, modules: Optional[Mapping[str, Module]] = None) -> None:
        super().__init__()
        if modules is not None:
            self.update(modules)
    
    def __getitem__(self, key: str) -> Module:
        return self._modules[key]

    def __setitem__(self, key: str, module: Module) -> None:
        self.add_module(key, module)

    def __delitem__(self, key: str) -> None:
        del self._modules[key]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[str]:
        return iter(self._modules)

    def __contains__(self, key: str) -> bool:
        return key in self._modules

    def clear(self) -> None:
        self._modules.clear()
    
    def pop(self, key: str) -> Module:
        v = self[key]
        del self[key]
        return v

    def keys(self):
        return self._modules.keys()

    def items(self) -> ItemsView[str, Module]:
        return self._modules.items()
    
    def values(self) -> ValuesView[Module]:
        return self._modules.values()

    def update(self, modules: Mapping[str, Module]) -> None:
        if isinstance(modules, (OrderedDict, ModuleDict, Mapping)):
            for key, module in modules.items():
                self[key] = module
        else:
            for j, m in enumerate(modules):
                if not isinstance(m, Iterable):
                    raise TypeError(
                        "ModuleDict update sequence element "
                        "#" + str(j) + " should be Iteralbe; is" + type(m).__name__
                    )
                if not len(m) == 2:
                    raise ValueError(
                        "ModuleDict update sequence element "
                        "#" + str(j) + " has length " + str(len(m)) + "; 2 is required"
                    )
                self[m[0]] = m[1]